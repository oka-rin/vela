"""Unit tests for Track 1 plugin fixes, compatibility, and ANF unlock."""
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.join(HERE, "..")
PY_MODS = os.path.join(PLUGIN_DIR, "py_modules")
I18N_DIR = os.path.join(PLUGIN_DIR, "src", "i18n")
if PY_MODS not in sys.path:
    sys.path.insert(0, PY_MODS)

import device  # noqa: E402
import npu  # noqa: E402
import npu_extra  # noqa: E402
import npu_updater  # noqa: E402
import presets  # noqa: E402
import profiles  # noqa: E402
import report  # noqa: E402
import sgsr3  # noqa: E402
import vela_launch  # noqa: E402

EXPECTED_LOCALES = ["de", "en", "es", "fr", "ja", "ko", "pt-BR", "ru", "uk", "zh-CN", "zh-TW"]
UNIX_HDR = "Num       RefCount Protocol Flags    Type St Inode Path\n"
UNIX_LINE = "0000000000000000: 00000002 00000000 00010000 0005 01 12345 @%s\n"


def _load_main_module():
    fake_logger = types.SimpleNamespace(
        info=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
        exception=lambda *a, **kw: None,
    )
    fake_decky = types.SimpleNamespace(
        logger=fake_logger,
        DECKY_PLUGIN_SETTINGS_DIR="",
        DECKY_USER_HOME="",
    )
    prev = sys.modules.get("decky")
    sys.modules["decky"] = fake_decky
    try:
        spec = importlib.util.spec_from_file_location("_vela_main_v0343", os.path.join(PLUGIN_DIR, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_decky
    finally:
        if prev is None:
            sys.modules.pop("decky", None)
        else:
            sys.modules["decky"] = prev


class TestMissingCdspFailFast(unittest.TestCase):
    """Task 1 (VELA-AVEUMK): Retroid Pocket Nova missing /dev/fastrpc-cdsp fail-fast."""

    def test_classify_error_no_cdsp_and_no_false_positive_on_diag_header(self):
        self.assertEqual(npu_updater.classify_error("no_cdsp", []), "no_cdsp")
        self.assertEqual(
            npu_updater.classify_error("exit:1", ["Vela NPU: FAILED - /dev/fastrpc-cdsp is missing on this device"]),
            "no_cdsp",
        )
        self.assertEqual(
            npu_updater.classify_error("exit:1", ["udevadm wait /dev/fastrpc-cdsp timed out"]),
            "no_cdsp",
        )
        self.assertEqual(
            npu_updater.classify_error("exit:1", ["ls: cannot access '/dev/fastrpc-cdsp': No such file or directory"]),
            "no_cdsp",
        )
        # Normal user-worker failure diagnostic dump header must NOT be misclassified as no_cdsp
        self.assertEqual(
            npu_updater.classify_error(
                "service_start_failed:exit 1",
                ["--- dev/fastrpc-cdsp ---", "  crw-r----- 1 root fastrpc 236, 0 /dev/fastrpc-cdsp"],
            ),
            "service_failed",
        )

    def test_updater_fails_fast_when_cdsp_missing(self):
        with tempfile.TemporaryDirectory() as td:
            u = npu_updater.NpuUpdater(
                td,
                log=lambda *_: None,
                ext_release_path=os.path.join(td, "no-ext"),
                ext_raw_path=os.path.join(td, "no-raw"),
                helper_path=os.path.join(td, "no-helper"),
                home=os.path.join(td, "home"),
                rootless_check=lambda: True,
                cdsp_check=lambda: False,
            )
            st = u.status(refresh_remote=False)
            self.assertFalse(st["cdsp_present"])
            self.assertEqual(u.start(password=None, game_running=False), {"ok": False, "error": "no_cdsp"})
            self.assertEqual(u.migrate_to_user(password="pw", game_running=False), {"ok": False, "error": "no_cdsp"})
            self.assertEqual(u.status()["job"]["state"], "idle")

            # Direct worker invocations also fail fast with error_code="no_cdsp" without touching network/subprocess
            u._run_worker(pwless=True, password=None)
            job = u.status()["job"]
            self.assertEqual(job["state"], "error")
            self.assertEqual(job["error"], "no_cdsp")
            self.assertEqual(job["error_code"], "no_cdsp")

            u._run_user_worker()
            job_u = u.status()["job"]
            self.assertEqual(job_u["state"], "error")
            self.assertEqual(job_u["error_code"], "no_cdsp")

    def test_cdsp_present_helper(self):
        with tempfile.TemporaryDirectory() as td:
            missing = os.path.join(td, "fastrpc-cdsp")
            self.assertFalse(npu_updater.cdsp_present((missing,)))
            open(missing, "w").close()
            self.assertTrue(npu_updater.cdsp_present((missing,)))


class TestDx12VulkanObservedApiFix(unittest.TestCase):
    """Task 2 (VELA-NW4ZF3): Startup OptiScaler config banner must not detect DX12 games as Vulkan."""

    def test_dx12_banner_not_detected_as_vulkan(self):
        dx12_banner = (
            "[12:00:01.000] [I] OptiScaler Config:\n"
            "[12:00:01.001] [I]  Upscalers.Dx12Upscaler: sgsr3\n"
            "[12:00:01.001] [I]  Upscalers.Dx11Upscaler: sgsr3_12\n"
            "[12:00:01.001] [I]  Upscalers.VulkanUpscaler: sgsr3\n"
            "[12:00:01.100] [I] hkD3D12CreateDevice Adapter Desc: Turnip Adreno (TM) 830\n"
            "[12:00:01.150] [I] Detected GPUs:\n"
            "[12:00:01.151] [I]  Turnip Adreno (TM) 830\n"
        )
        self.assertIsNone(sgsr3.observed_api(dx12_banner))
        # No bogus vulkan_try_dx12 hint when the game only printed the startup config banner
        h = presets.hint(
            {"kind": "fsr4", "model": "fsr4", "npu": True},
            {
                "running": True,
                "log": {"sgsr3": False, "observed_api": sgsr3.observed_api(dx12_banner)},
                "has_dx12": True,
                "npu": {"layer_found": True, "service": {"installed": True, "k1h_running": True}},
            },
        )
        self.assertIsNone(h)

        # Once game creates its own DX12 device after Detected GPUs:, observed_api is "dx12"
        self.assertEqual(
            sgsr3.observed_api(dx12_banner + "[12:00:02.000] [I] hkD3D12CreateDevice Adapter Desc: Turnip Adreno\n"),
            "dx12",
        )
        # Real Vulkan upscaler / swapchain logs still detect as "vulkan"
        for marker in ("NVSDK_NGX_VULKAN_Init ok", "hkvkCreateSwapchainKHR ok", "Creating Vulkan upscaler"):
            self.assertEqual(sgsr3.observed_api(dx12_banner + marker + "\n"), "vulkan")


class TestOnimushaProfile(unittest.TestCase):
    """Task 3 (VELA-NW4ZF3): RE Engine profile for Onimusha: Way of the Sword."""

    def test_onimusha_profile_and_shortcut_exe(self):
        p = profiles.profile("2638890")
        self.assertIsNotNone(p)
        self.assertEqual(p["name"], "Onimusha: Way of the Sword")
        self.assertTrue(profiles.fresh_views("2638890"))
        self.assertEqual(profiles.ini_overrides("2638890"), {("Spoofing", "Dxgi"): "false"})
        self.assertEqual(profiles.EXES.get("onimushawots.exe"), "2638890")

        # Shortcut linking works cleanly via exe name
        profiles.link_shortcut("999001", "OnimushaWotS.exe")
        try:
            self.assertEqual(profiles.key("999001"), "2638890")
            self.assertTrue(profiles.fresh_views("999001"))
            self.assertEqual(profiles.ini_overrides("999001"), {("Spoofing", "Dxgi"): "false"})
        finally:
            profiles.link_shortcut("999001", "")


class TestLastCampfireUniversalSrHardening(unittest.TestCase):
    """Task 4 (VELA-HS6CSN): VK_ADD_IMPLICIT_LAYER_PATH injection, live dir permissions, and srWaiting UX."""

    def test_inject_npusr_env_adds_implicit_layer_path_and_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            layer_dir = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d")
            os.makedirs(layer_dir, exist_ok=True)
            kits = os.path.join(td, "settings", "kits")
            os.makedirs(kits, exist_ok=True)
            live_dir = os.path.join(td, "live")

            # Disabled / no Vela layer -> untouched
            base = {"HOME": home, "SteamAppId": "990630"}
            self.assertEqual(vela_launch.inject_npusr_env(base, home=home, live_dir=live_dir, kits=kits), base)

            # VELA_NPUSR=1 -> appends implicit_layer.d additively & defaults live/log files
            env_sr = {"HOME": home, "SteamAppId": "990630", "VELA_NPUSR": "1", "VK_ADD_IMPLICIT_LAYER_PATH": "/etc/vulkan/implicit_layer.d"}
            out = vela_launch.inject_npusr_env(env_sr, home=home, live_dir=live_dir, kits=kits)
            self.assertEqual(out["VK_ADD_IMPLICIT_LAYER_PATH"], f"/etc/vulkan/implicit_layer.d{os.pathsep}{layer_dir}")
            self.assertEqual(out["VELA_NPUSR_LIVE_FILE"], os.path.join(live_dir, "npusr-990630.ini"))
            self.assertEqual(out["VELA_NPUSR_LOG_FILE"], os.path.join(live_dir, "npusr-990630.log"))

            # Idempotent: does not duplicate layer_dir
            out2 = vela_launch.inject_npusr_env(out, home=home, live_dir=live_dir, kits=kits)
            self.assertEqual(out2["VK_ADD_IMPLICIT_LAYER_PATH"], out["VK_ADD_IMPLICIT_LAYER_PATH"])

            # Anti-cheat blocked -> untouched
            ac_env = {"HOME": home, "SteamAppId": "1172470", "VELA_NPUSR": "1"}
            self.assertNotIn("VK_ADD_IMPLICIT_LAYER_PATH", vela_launch.inject_npusr_env(ac_env, home=home, live_dir=live_dir, kits=kits))

    def test_frontend_waiting_ux_present(self):
        with open(os.path.join(PLUGIN_DIR, "src", "index.tsx"), encoding="utf-8") as fh:
            tsx = fh.read()
        self.assertIn('t("npu_extra.sr.waitingNoSwap")', tsx)
        self.assertIn('t("npu_extra.sr.waitingInit")', tsx)


class TestReportBootIommuFilter(unittest.TestCase):
    """Task 5 (VELA-HS6CSN): Exclude boot-time 15000000.iommu SMMU faults from gameplay gpu_faults."""

    def test_boot_15000000_iommu_excluded_while_real_gpu_faults_kept(self):
        boot_smmu = [
            "arm-smmu 15000000.iommu: Unhandled context fault: fsr=0x402, iova=0x00000000, fsynr=0x1, cbfrsynra=0x0, cb=0",
            "arm-smmu 15000000.iommu: Unhandled context fault: fsr=0x402, iova=0x10000000",
        ]
        real_gpu = [
            "adreno 3d00000.gpu: [drm:a6xx_irq] *** gpu fault ring 0 fence 1234",
            "arm-smmu 3da0000.iommu: Unhandled context fault: fsr=0x402, iova=0x80000000",
            "adreno_fault_handler: GPU page fault",
        ]
        for line in boot_smmu:
            self.assertFalse(report.is_gpu_fault_line(line), line)
        for line in real_gpu:
            self.assertTrue(report.is_gpu_fault_line(line), line)

        fl_boot = report.assess("", {}, boot_smmu)
        self.assertEqual(fl_boot["gpu_faults"], 0)
        self.assertNotIn("gpu_faults", fl_boot["why"])

        fl_mixed = report.assess("", {}, boot_smmu + real_gpu)
        self.assertEqual(fl_mixed["gpu_faults"], 3)
        self.assertIn("gpu_faults", fl_mixed["why"])

    def test_build_narrows_window_to_recorded_run_when_no_optiscaler_log(self):
        with tempfile.TemporaryDirectory() as td:
            proc = os.path.join(td, "proc")
            os.makedirs(os.path.join(proc, "100"), exist_ok=True)
            with open(os.path.join(proc, "100", "cmdline"), "wb") as f:
                f.write(b"reaper\0SteamLaunch\0AppId=990630\0--\0/bin/game\0")
            clock = [1794340000.0]
            R = report.Reporter(
                os.path.join(td, "settings"), td, td,
                log=lambda *_: None, now=lambda: clock[0], proc=proc,
                runner=lambda *a, **k: (_ for _ in ()).throw(OSError("no tool")),
            )
            R.observe([])
            clock[0] += 100
            R.observe(["990630"])
            clock[0] += 60
            p = R.build("990630", "other", "", "%command%", None, "The Last Campfire", running=True)
            with zipfile.ZipFile(os.path.join(td, "settings", "reports", p["id"] + ".zip")) as z:
                meta = json.loads(z.read("meta.json"))
            # Window starts at run_start - WINDOW_BEFORE (not now - 1800s!)
            self.assertEqual(meta["window"][0], int(1794340100 - report.WINDOW_BEFORE))
            self.assertEqual(meta["window"][1], int(1794340160 + report.WINDOW_AFTER))


class TestFriendlySelfcheckErrors(unittest.TestCase):
    """Task 6 (AdumbroDeus): Plain-language structured errors on Try FrameGen on NPU."""

    def _make_npu(self, td, mode="sysext", diag_err=None, cdsp_nodes=()):
        home = os.path.join(td, "home")
        gdir = os.path.join(td, "graphs")
        ugdir = os.path.join(home, ".local", "share", "vela", "npu", "graphs")
        if mode == "user":
            os.makedirs(ugdir, exist_ok=True)
            open(os.path.join(ugdir, npu.FULL_GRAPHS[0]), "wb").write(b"QNN")
        else:
            os.makedirs(gdir, exist_ok=True)
            open(os.path.join(gdir, npu.FULL_GRAPHS[0]), "wb").write(b"QNN")
        n = npu.Npu(
            os.path.join(PLUGIN_DIR, "assets", "npu"), home, td,
            log=lambda *_: None,
            proc_net_unix=os.path.join(td, "unix_empty"),
            systemctl=lambda u: "failed",
            graph_dir=gdir,
            user_graph_dir=ugdir if mode == "user" else os.path.join(td, "no_user"),
            user_lib_dir=os.path.join(home, ".local", "share", "vela", "npu", "lib"),
            user_systemctl=lambda u: "failed",
            cdsp_nodes=cdsp_nodes,
        )
        if diag_err is not None:
            n._read_diag_status = lambda _m: {"last_error": diag_err}
        else:
            n._read_diag_status = lambda _m: {}
        return n

    def test_raw_systemd_error_never_leaks_and_maps_to_structured_codes(self):
        raw_systemd = (
            "Job for vela-npu.service failed because the control process exited with error code.\n"
            'See "systemctl status vela-npu.service" and "journalctl -xeu vela-npu.service" for details.'
        )
        with tempfile.TemporaryDirectory() as td:
            # 1. sudo -n fails with systemctl restart error (not a password prompt!) -> structured selfcheck_err, not needs_password
            n_sys = self._make_npu(td, mode="sysext", diag_err="self-check exit 4")

            def fake_run_sys(cmd, **kw):
                if "show" in cmd:
                    return types.SimpleNamespace(returncode=0, stdout="4\nexit-code\n", stderr="")
                return types.SimpleNamespace(returncode=1, stdout="", stderr=raw_systemd)

            with mock.patch.object(os, "geteuid", return_value=1000, create=True), \
                 mock.patch.object(subprocess, "run", side_effect=fake_run_sys):
                with self.assertRaises(RuntimeError) as ctx:
                    n_sys.set_selfcheck_mode("fg_only")
            self.assertEqual(str(ctx.exception), "selfcheck_err:selfcheck_failed")
            self.assertNotIn("Job for vela-npu.service", str(ctx.exception))

            # 2. sudo -S with wrong password -> Incorrect sudo password (mapped to localized bad_password in UI)
            def fake_bad_pw(cmd, **kw):
                return types.SimpleNamespace(returncode=1, stdout="", stderr="sudo: 1 incorrect password attempt")

            with mock.patch.object(os, "geteuid", return_value=1000, create=True), \
                 mock.patch.object(subprocess, "run", side_effect=fake_bad_pw):
                with self.assertRaises(RuntimeError) as ctx_pw:
                    n_sys.set_selfcheck_mode("fg_only", password="wrong")
            self.assertEqual(str(ctx_pw.exception), "Incorrect sudo password")

            # 3. User-mode restart fails with DSP shell mismatch -> selfcheck_err:dsp_mismatch
            n_usr = self._make_npu(td, mode="user", diag_err="FastRPC init failed 0x80000416")

            def fake_run_usr(cmd, **kw):
                if "daemon-reload" in cmd:
                    return types.SimpleNamespace(returncode=0, stdout="", stderr="")
                if "show" in cmd:
                    return types.SimpleNamespace(returncode=0, stdout="2\nexit-code\n", stderr="")
                return types.SimpleNamespace(returncode=1, stdout="", stderr=raw_systemd)

            with mock.patch.object(subprocess, "run", side_effect=fake_run_usr):
                with self.assertRaises(RuntimeError) as ctx_u:
                    n_usr.set_selfcheck_mode("fg_only")
            self.assertEqual(str(ctx_u.exception), "selfcheck_err:dsp_mismatch")

            # 4. Missing cDSP node -> selfcheck_err:no_cdsp
            n_cdsp = self._make_npu(td, mode="user", cdsp_nodes=(os.path.join(td, "missing-cdsp"),))
            with mock.patch.object(subprocess, "run", side_effect=fake_run_usr):
                with self.assertRaises(RuntimeError) as ctx_c:
                    n_cdsp.set_selfcheck_mode("fg_only")
            self.assertEqual(str(ctx_c.exception), "selfcheck_err:no_cdsp")

            # 5. Generic service failure -> selfcheck_err:service_failed
            n_gen = self._make_npu(td, mode="user")
            with mock.patch.object(subprocess, "run", side_effect=lambda cmd, **kw: types.SimpleNamespace(
                returncode=0 if ("daemon-reload" in cmd or "show" in cmd) else 1,
                stdout="" if "show" in cmd else "",
                stderr="" if ("daemon-reload" in cmd or "show" in cmd) else raw_systemd,
            )):
                with self.assertRaises(RuntimeError) as ctx_g:
                    n_gen.set_selfcheck_mode("fg_only")
            self.assertEqual(str(ctx_g.exception), "selfcheck_err:service_failed")


class TestArmadaCompositorFgGuard(unittest.TestCase):
    """Task 7: ArmadaOS #1210 Gamescope compositor Frame Generation double-FG guard."""

    def test_detect_conflicts_and_standby_skip(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            cfg_dir = os.path.join(home, ".config", "armada")
            os.makedirs(cfg_dir, exist_ok=True)
            tw_path = os.path.join(cfg_dir, "game-tweaks.json")
            perf_path = os.path.join(td, "perf-state.json")

            # Global frameGeneration=true with per-game false override
            with open(tw_path, "w", encoding="utf-8") as f:
                json.dump({"global": {"frameGeneration": True}, "games": {"222": {"frameGeneration": False}}}, f)

            # Empty launch options still catch Armada compositor FG when Vela FG is ON
            c_on = npu_extra.detect_conflicts("", sr="off", fg=True, home=home, appid="111", perf_state_path=perf_path)
            self.assertEqual([c["id"] for c in c_on], ["armada_compositor_fg"])
            # Per-game explicit false suppresses conflict when not overridden in perf-state
            c_off = npu_extra.detect_conflicts("", sr="off", fg=True, home=home, appid="222", perf_state_path=perf_path)
            self.assertEqual(c_off, [])
            # No conflict when Vela FG is OFF
            self.assertEqual(npu_extra.detect_conflicts("", sr="cunny", fg=False, home=home, appid="111", perf_state_path=perf_path), [])

            # Live perf-state.json enables compositor FG -> detected
            with open(tw_path, "w", encoding="utf-8") as f:
                json.dump({"global": {"frameGeneration": False}}, f)
            with open(perf_path, "w", encoding="utf-8") as f:
                json.dump({"override": {"frameGeneration": True}}, f)
            c_perf = npu_extra.detect_conflicts("", sr="off", fg=True, home=home, appid="111", perf_state_path=perf_path, running=True)
            self.assertEqual([c["id"] for c in c_perf], ["armada_compositor_fg"])

            # Launch option token detection
            c_env = npu_extra.detect_conflicts(
                "GAMESCOPE_FRAME_GENERATION=1 %command%", sr="off", fg=True,
                home=home, appid="111", perf_state_path=os.path.join(td, "no-perf.json"),
            )
            self.assertEqual([c["id"] for c in c_env], ["armada_compositor_fg"])
            self.assertEqual(c_env[0]["tokens"], ["GAMESCOPE_FRAME_GENERATION=1"])

            # vela_launch.inject_npufg_standby skips silently attaching VELA_NPUFG=1 when Armada FG is enabled
            man = os.path.join(home, vela_launch.NPUFG_MANIFEST)
            os.makedirs(os.path.dirname(man), exist_ok=True)
            open(man, "w").close()
            kits = os.path.join(td, "settings", "kits")
            nx_dir = os.path.join(td, "settings", "npu_extra")
            os.makedirs(kits, exist_ok=True)
            os.makedirs(nx_dir, exist_ok=True)
            with open(os.path.join(nx_dir, "111.json"), "w", encoding="utf-8") as f:
                json.dump({"fg": True}, f)

            env_in = {"HOME": home, "SteamAppId": "111"}
            env_blocked = vela_launch.inject_npufg_standby(
                env_in, home=home, kits=kits, vela_active=True, perf_state_path=perf_path,
            )
            self.assertNotIn("VELA_NPUFG", env_blocked)

            # Once Armada compositor FG is off, standby attaches normally
            os.remove(perf_path)
            env_ok = vela_launch.inject_npufg_standby(
                env_in, home=home, kits=kits, vela_active=True, perf_state_path=perf_path,
            )
            self.assertEqual(env_ok.get("VELA_NPUFG"), "1")


class TestAnfUnlockAndGracefulFallback(unittest.TestCase):
    """Task 8: Unlock Qualcomm ANF on SM8750 (v79), SM8850 (v81), and Q-7790 with readiness fallback."""

    def test_device_policy_unlocks_anf_on_v79_v81_and_q7790(self):
        with tempfile.TemporaryDirectory() as td:
            v79 = os.path.join(td, "v79")
            v81 = os.path.join(td, "v81")
            os.makedirs(v79)
            os.makedirs(v81)
            open(os.path.join(v79, "nf4_k1h.bin"), "wb").write(b"g")
            open(os.path.join(v81, "nf4_k1h.bin"), "wb").write(b"g")

            p_q = device.policy({"soc": "Q7790"}, ())
            self.assertTrue(p_q["anf"])
            self.assertFalse(p_q["anf_check"])

            p_79 = device.policy({"soc": "SM8750"}, (v79,))
            self.assertTrue(p_79["anf"])
            self.assertFalse(p_79["anf_check"])
            self.assertFalse(device.policy({"soc": "SM8750"}, ()).get("anf", False))

            p_81 = device.policy({"soc": "SM8850"}, (), (v81,))
            self.assertTrue(p_81["anf"])
            self.assertFalse(p_81["anf_check"])
            self.assertFalse(device.policy({"soc": "SM8850"}, (), ()).get("anf", False))

    def test_npu_service_anf_wpack_readiness_and_graceful_fallback(self):
        main_mod, _ = _load_main_module()
        P = main_mod.Plugin()
        with tempfile.TemporaryDirectory() as td:
            gdir = os.path.join(td, "graphs")
            pdir = os.path.join(gdir, "packs")
            v79 = os.path.join(gdir, "v79")
            os.makedirs(pdir)
            os.makedirs(v79)
            open(os.path.join(pdir, "fsr4.wpack"), "wb").write(b"VWP2")
            open(os.path.join(pdir, "anf.wpack"), "wb").write(b"VWP2")
            chip_79 = device.policy({"soc": "SM8750"}, (v79,))
            self.assertTrue(chip_79["anf"])

            # Case A: daemon running with FSR4 socket only, anf.wpack NOT yet compiled (0 ANF sockets, 0 ANF .bin) -> graceful fallback!
            unix_no_anf = os.path.join(td, "unix_no_anf")
            with open(unix_no_anf, "w", encoding="utf-8") as f:
                f.write(UNIX_HDR + (UNIX_LINE % npu.K1H_SOCKET))
            n_wait = npu.Npu(td, td, td, log=lambda *_: None, proc_net_unix=unix_no_anf,
                             systemctl=lambda u: "active", graph_dir=gdir, chip=chip_79, cdsp_nodes=())
            svc_wait = n_wait.service(fresh=True)
            self.assertTrue(svc_wait["anf_wpack"])
            self.assertEqual(svc_wait["anf_graphs"], list(npu.ANF_FAMILIES))
            self.assertFalse(svc_wait["anf_ready"])
            s3_wait = {"anf_available": True, "npu": {"layer_found": True, "service": svc_wait}}
            self.assertFalse(P._anf_offered(s3_wait, chip_79))

            # Case B: daemon running AND an ANF socket is bound -> anf_ready=True, ANF offered!
            unix_with_anf = os.path.join(td, "unix_with_anf")
            with open(unix_with_anf, "w", encoding="utf-8") as f:
                f.write(UNIX_HDR + (UNIX_LINE % npu.K1H_SOCKET) + (UNIX_LINE % "fsr4npud_anf540s32"))
            n_ok = npu.Npu(td, td, td, log=lambda *_: None, proc_net_unix=unix_with_anf,
                           systemctl=lambda u: "active", graph_dir=gdir, chip=chip_79, cdsp_nodes=())
            svc_ok = n_ok.service(fresh=True)
            self.assertTrue(svc_ok["anf_ready"])
            self.assertEqual(svc_ok["anf_running"], ["anf540s32"])
            s3_ok = {"anf_available": True, "npu": {"layer_found": True, "service": svc_ok}}
            self.assertTrue(P._anf_offered(s3_ok, chip_79))

            # Case C: compiled anf540s32.bin inside v79 chip graph_dir -> discovered even without anf.wpack
            os.remove(os.path.join(pdir, "anf.wpack"))
            open(os.path.join(v79, "anf540s32.bin"), "wb").write(b"bin")
            svc_bin = n_wait.service(fresh=True)
            self.assertEqual(svc_bin["anf_graphs"], ["anf540s32"])
            self.assertTrue(svc_bin["anf_ready"])
            self.assertTrue(P._anf_offered({"anf_available": True, "npu": {"layer_found": True, "service": svc_bin}}, chip_79))


class TestI18nParityAndPlainCopy(unittest.TestCase):
    """Task 9: All 11 locales have all new keys, zero em-dashes, zero jargon, zero 'speed' in en.json."""

    NEW_KEYS = (
        "npu_upd.errNoCdsp",
        "npu_extra.sr.waitingInit",
        "npu_extra.sr.waitingNoSwap",
        "warn.armada_compositor_fg",
        "sys.selfcheckErr.bad_password",
        "sys.selfcheckErr.no_cdsp",
        "sys.selfcheckErr.dsp_mismatch",
        "sys.selfcheckErr.selfcheck_failed",
        "sys.selfcheckErr.hardware_init",
        "sys.selfcheckErr.timeout",
        "sys.selfcheckErr.service_failed",
    )

    def test_all_11_locales_have_clean_new_keys(self):
        with open(os.path.join(I18N_DIR, "en.json"), encoding="utf-8") as fh:
            en = json.load(fh)
        for k in self.NEW_KEYS:
            val = en.get(k)
            self.assertTrue(isinstance(val, str) and val.strip(), f"en.json missing {k}")
            self.assertNotIn("\u2014", val, f"em-dash in en.json {k}")
            self.assertNotRegex(val, re.compile(r"\bspeed\b", re.I), f"forbidden 'speed' in en.json {k}")
            for jargon in ("fastrpc", "cdsp", "systemd", "systemctl", "swapchain", "0x80000416", "qairt", "vtcm", "wpack"):
                self.assertNotIn(jargon, val.lower(), f"jargon '{jargon}' in en.json {k}")

        for loc in EXPECTED_LOCALES:
            with open(os.path.join(I18N_DIR, f"{loc}.json"), encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(set(data.keys()), set(en.keys()), f"key mismatch in {loc}.json")
            for k in self.NEW_KEYS:
                val = data[k]
                self.assertTrue(isinstance(val, str) and val.strip(), f"{loc}.json empty {k}")
                self.assertNotIn("\u2014", val, f"em-dash in {loc}.json {k}")


if __name__ == "__main__":
    unittest.main()
