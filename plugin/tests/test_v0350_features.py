"""Unit tests for Vela v0.35.0 features: fg_engine, vrs_mode, Auto-DRS, 3x SR models, gffe_hist, i18n, and version parity."""
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.join(HERE, "..")
REPO_R0101 = os.path.join(PLUGIN_DIR, "..")
PY_MODS = os.path.join(PLUGIN_DIR, "py_modules")
I18N_DIR = os.path.join(PLUGIN_DIR, "src", "i18n")
if PY_MODS not in sys.path:
    sys.path.insert(0, PY_MODS)

import device  # noqa: E402
import live  # noqa: E402
import npu_extra  # noqa: E402
import npu_updater  # noqa: E402
import sgsr3  # noqa: E402
import vela_launch  # noqa: E402

EXPECTED_LOCALES = ["de", "en", "es", "fr", "ja", "ko", "pt-BR", "ru", "uk", "zh-CN", "zh-TW"]
UNIX_HDR = "Num       RefCount Protocol Flags    Type St Inode Path\n"
UNIX_LINE = "0000000000000000: 00000002 00000000 00010000 0005 01 12345 @%s\n"


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _make_nx(td, *, soc="SM8550", gpu="Adreno 740", sockets=(), graphs=(), wpack_bytes=None, proc_root=None):
    assets = os.path.join(td, "assets")
    home = os.path.join(td, "home")
    settings = os.path.join(td, "settings")
    gdir = os.path.join(td, "graphs")
    live_dir = os.path.join(td, "live")
    proc_r = proc_root or os.path.join(td, "proc")
    for d in (assets, home, settings, gdir, live_dir, proc_r):
        os.makedirs(d, exist_ok=True)
    for lib, man, lname in (
        (npu_extra.SR_LIB, npu_extra.SR_MANIFEST, npu_extra.SR_LAYER),
        (npu_extra.FG_LIB, npu_extra.FG_MANIFEST, npu_extra.FG_LAYER),
    ):
        with open(os.path.join(assets, lib), "wb") as f:
            f.write(b"\x7fELF")
        with open(os.path.join(assets, man), "w", encoding="utf-8") as f:
            json.dump({"file_format_version": "1.2.0", "layer": {"name": lname}}, f)
    for g in graphs:
        with open(os.path.join(gdir, g), "wb") as f:
            f.write(b"QNN")
    if wpack_bytes is not None:
        pdir = os.path.join(gdir, "packs")
        os.makedirs(pdir, exist_ok=True)
        with open(os.path.join(pdir, "sr.wpack"), "wb") as f:
            f.write(wpack_bytes)
    proc_unix = os.path.join(td, "unix")
    with open(proc_unix, "w", encoding="utf-8") as f:
        f.write(UNIX_HDR)
        for s in sockets:
            f.write(UNIX_LINE % s)
    dev = {"soc": soc, "gpu": gpu} if soc else {"soc": None, "machine": "SM8250", "gpu": gpu}
    chip = device.policy(dev, v79_dirs=(gdir,) if soc == "SM8750" else (), v81_dirs=(gdir,) if soc == "SM8850" else ())
    nx = npu_extra.NpuExtra(
        assets, home, settings, log=lambda *_: None,
        proc_net_unix=proc_unix, graph_dir=gdir, chip=chip, dev=dev,
        live_dir=live_dir, proc_root=proc_r,
    )
    return nx, home, settings, live_dir, proc_r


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
        spec = importlib.util.spec_from_file_location("_vela_main_v0350", os.path.join(PLUGIN_DIR, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_decky
    finally:
        if prev is None:
            sys.modules.pop("decky", None)
        else:
            sys.modules["decky"] = prev


class TestFgEngine(unittest.TestCase):
    def test_auto_selection_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            nx, home, settings, live_dir, _ = _make_nx(
                td, soc="SM8550", gpu="Adreno 740",
                graphs=npu_extra.SR_GRAPHS + npu_extra.FG_GRAPHS,
            )
            self.assertTrue(nx.fg_engine_supported())

            # Standalone FG with engine=auto -> writes engine=npu, does NOT emit VELA_NPUFG_ENGINE in launch options
            lo1 = nx.apply("1091500", "%command%", fg=True)
            self.assertNotIn("VELA_NPUFG_ENGINE=", lo1)
            fg_ini = _read(nx.live_fg_path("1091500"))
            self.assertIn("engine=npu\n", fg_ini)
            st1 = nx.status("1091500")
            self.assertEqual(st1["fg_engine"], "auto")
            self.assertEqual(st1["fg_engine_resolved"], "npu")
            self.assertTrue(st1["fg_engine_supported"])

            # Stack Universal NPU Upscaler (cunny) with FG -> auto smartly switches live INI to engine=qcom_bm!
            lo2 = nx.apply("1091500", lo1, sr="cunny")
            self.assertNotIn("VELA_NPUFG_ENGINE=", lo2)
            fg_ini2 = _read(nx.live_fg_path("1091500"))
            self.assertIn("engine=qcom_bm\n", fg_ini2)
            self.assertEqual(nx.status("1091500")["fg_engine_resolved"], "qcom_bm")

            # Enhance (0ms NPU) does not contend for NPU -> auto stays on engine=npu
            lo_enh = nx.apply("1091500", lo2, sr="enhance")
            self.assertIn("engine=npu\n", _read(nx.live_fg_path("1091500")))

            # Explicit override to qcom_hybrid -> writes engine=qcom_hybrid AND VELA_NPUFG_ENGINE=qcom_hybrid
            lo3 = nx.apply("1091500", lo_enh, fg_engine="qcom_hybrid")
            self.assertIn("VELA_NPUFG_ENGINE=qcom_hybrid", lo3)
            self.assertIn("engine=qcom_hybrid\n", _read(nx.live_fg_path("1091500")))
            self.assertEqual(nx.status("1091500")["fg_engine"], "qcom_hybrid")
            self.assertEqual(nx.status("1091500")["fg_engine_resolved"], "qcom_hybrid")

            # Explicit override to npu while stacked with cunny -> honors user override live
            lo4 = nx.apply("1091500", lo3, sr="cunny", fg_engine="npu")
            self.assertIn("VELA_NPUFG_ENGINE=npu", lo4)
            self.assertIn("engine=npu\n", _read(nx.live_fg_path("1091500")))

            # vela_launch.inject_npufg_standby forwards explicit fg_engine -> VELA_NPUFG_ENGINE
            kits = os.path.join(settings, "kits")
            os.makedirs(kits, exist_ok=True)
            man = os.path.join(home, vela_launch.NPUFG_MANIFEST)
            os.makedirs(os.path.dirname(man), exist_ok=True)
            with open(man, "w", encoding="utf-8"):
                pass
            env_out = vela_launch.inject_npufg_standby(
                {"HOME": home, "SteamAppId": "1091500"}, home=home, kits=kits, vela_active=True,
                perf_state_path=os.path.join(td, "no-perf.json"),
            )
            self.assertEqual(env_out.get("VELA_NPUFG_ENGINE"), "npu")

            # Clean orphan cleanup removes VELA_NPUFG_ENGINE cleanly
            self.assertEqual(nx.clean_orphaned_fg("VELA_NPUFG_ENGINE=qcom_bm %command%"), "")

    def test_supported_soc_gating(self):
        for soc, gpu in (
            ("SM8550", "Adreno 740"),
            ("SM8650", "Adreno 750"),
            ("SM8750", "Adreno 830"),
            ("SM8850", "Adreno 840"),
            ("Q7790", "Adreno 722"),
        ):
            with self.subTest(soc=soc):
                self.assertTrue(npu_extra.qcom_bm_supported(dev={"soc": soc, "gpu": gpu}))
        # Unsupported chip (RP5 / SM8250 / Adreno 650) hides selector
        self.assertFalse(npu_extra.qcom_bm_supported(chip=device.policy({"soc": None, "machine": "SM8250", "gpu": "Adreno 650"}), dev={"soc": None, "gpu": "Adreno 650"}))
        # Q7790 shows selector but auto stays on npu unless user picks qcom_bm manually
        self.assertEqual(npu_extra.resolve_fg_engine("auto", sr="cunny", dev={"soc": "Q7790", "gpu": "Adreno 722"}), "npu")
        self.assertEqual(npu_extra.resolve_fg_engine("auto", sr="cunny", dev={"soc": "SM8750", "gpu": "Adreno 830"}), "qcom_bm")


class TestVrsSmartShading(unittest.TestCase):
    def test_live_ini_both_layers_and_vela_launch_arming(self):
        with tempfile.TemporaryDirectory() as td:
            nx, home, settings, live_dir, proc_r = _make_nx(
                td, soc="SM8550", gpu="Adreno 740",
                graphs=npu_extra.SR_GRAPHS + npu_extra.FG_GRAPHS,
            )
            kits = os.path.join(settings, "kits")
            os.makedirs(kits, exist_ok=True)
            sr_man = os.path.join(home, vela_launch.NPUSR_MANIFESTS[0])
            os.makedirs(os.path.dirname(sr_man), exist_ok=True)
            with open(sr_man, "w", encoding="utf-8"):
                pass

            # Default off -> zero overhead: no VELA_VRS injected by vela_launch
            base_env = {"HOME": home, "SteamAppId": "777"}
            self.assertEqual(vela_launch.apply_vrs_env(base_env, appid="777", kits=kits, home=home, live_dir=live_dir), base_env)

            # Enable VRS balanced (1) -> writes vrs=1 to BOTH npufg and npusr live INIs, emits VELA_VRS=1
            lo1 = nx.apply("777", "%command%", vrs_mode="balanced")
            self.assertIn("VELA_VRS=1", lo1)
            self.assertIn("vrs=1\n", _read(nx.live_fg_path("777")))
            self.assertIn("vrs=1\n", _read(nx.live_sr_path("777")))
            self.assertEqual(nx.status("777")["vrs_mode"], "balanced")

            # vela_launch.apply_vrs_env sets VELA_VRS=1 and standalone npusr standby when FG/SR off
            env1 = vela_launch.apply_vrs_env(base_env, appid="777", kits=kits, home=home, live_dir=live_dir)
            self.assertEqual(env1.get("VELA_VRS"), "1")
            self.assertEqual(env1.get("VELA_NPUSR"), "1")
            self.assertEqual(env1.get("VELA_NPUSR_MODEL"), "off")

            # Explicit user VELA_VRS=arm is preserved!
            env_arm = vela_launch.apply_vrs_env({**base_env, "VELA_VRS": "arm"}, appid="777", kits=kits, home=home, live_dir=live_dir)
            self.assertEqual(env_arm.get("VELA_VRS"), "arm")

            # Switch to performance (2) live -> both INIs get vrs=2
            lo2 = nx.apply("777", lo1, vrs_mode="performance")
            self.assertIn("VELA_VRS=2", lo2)
            self.assertIn("vrs=2\n", _read(nx.live_fg_path("777")))
            self.assertIn("vrs=2\n", _read(nx.live_sr_path("777")))

            # Running process detection: armed vs not armed
            p1 = os.path.join(proc_r, "4242")
            os.makedirs(p1)
            with open(os.path.join(p1, "environ"), "wb") as f:
                f.write(b"SteamAppId=777\x00PATH=/usr/bin\x00")
            st_unarmed = nx.status("777", running=True)
            self.assertFalse(st_unarmed["vrs_armed"])
            self.assertTrue(st_unarmed["vrs_needs_restart"])

            with open(os.path.join(p1, "environ"), "wb") as f:
                f.write(b"SteamAppId=777\x00VELA_VRS=1\x00")
            st_armed = nx.status("777", running=True)
            self.assertTrue(st_armed["vrs_armed"])
            self.assertFalse(st_armed["vrs_needs_restart"])

            # Hot-toggle back to off -> writes vrs=0 to BOTH INIs and restores launch options cleanly
            lo3 = nx.apply("777", lo2, vrs_mode="off")
            self.assertEqual(lo3, "%command%")
            self.assertIn("vrs=0\n", _read(nx.live_fg_path("777")))
            self.assertIn("vrs=0\n", _read(nx.live_sr_path("777")))
            self.assertEqual(nx.status("777")["vrs_mode"], "off")

            # Anti-cheat blocked -> apply_vrs_env does nothing
            nx.apply("1172470", "%command%", vrs_mode="balanced")
            ac_env = {"HOME": home, "SteamAppId": "1172470"}
            self.assertNotIn("VELA_VRS", vela_launch.apply_vrs_env(ac_env, appid="1172470", kits=kits, home=home, live_dir=live_dir))


class TestAutoDrs(unittest.TestCase):
    def test_live_json_and_tmp_ini_contract(self):
        with tempfile.TemporaryDirectory() as td:
            old_tmp = live.TMP_DIR
            live.TMP_DIR = os.path.join(td, "tmp_live")
            try:
                lv = live.Live(td, log=lambda *_: None)
                # Enable Auto-DRS at 40 FPS -> writes drs_target_fps=40 + defaults 1.5..2.95
                out = lv.set("1091500", {"model": "fsr4", "drs_target_fps": 40})
                self.assertEqual(out["drs_target_fps"], 40)
                self.assertEqual(out["drs_min_scale"], 1.5)
                self.assertEqual(out["drs_max_scale"], 2.95)
                ini_txt = _read(os.path.join(live.TMP_DIR, "1091500.ini"))
                self.assertIn("drs_target_fps=40\n", ini_txt)
                self.assertIn("drs_min_scale=1.5\n", ini_txt)
                self.assertIn("drs_max_scale=2.95\n", ini_txt)
                # JSON persisted cleanly
                j = _load_json(os.path.join(td, "live", "1091500.json"))
                self.assertEqual(j["drs_target_fps"], 40)
                self.assertEqual(j["drs_min_scale"], 1.5)
                self.assertEqual(j["drs_max_scale"], 2.95)

                # Turn off (0) -> removes drs_* keys while keeping model
                out_off = lv.set("1091500", {"drs_target_fps": 0})
                self.assertEqual(out_off, {"model": "fsr4"})
                ini_off = _read(os.path.join(live.TMP_DIR, "1091500.ini"))
                self.assertNotIn("drs_target_fps", ini_off)
                self.assertNotIn("drs_min_scale", ini_off)

                # All supported target presets accepted; invalid rejected
                for fps in (30, 40, 45, 60):
                    self.assertEqual(live.clean({"drs_target_fps": fps})["drs_target_fps"], fps)
                self.assertEqual(live.clean({"drs_target_fps": 12}), {})
                self.assertEqual(live.clean({"drs_target_fps": "bogus"}), {})
                self.assertEqual(live.clean({"drs_min_scale": 1.5}), {})  # dropped when drs_target_fps off

                # main.Plugin._set_drs_target_fps validates & updates live
                main_mod, _ = _load_main_module()
                p = main_mod.Plugin()
                p.live = lv
                p.advisor = None
                res = p._set_drs_target_fps("1091500", 45)
                self.assertEqual(res["drs_target_fps"], 45)
                self.assertEqual(res["drs_min_scale"], 1.5)
                self.assertEqual(res["drs_max_scale"], 2.95)
                with self.assertRaises(ValueError):
                    p._set_drs_target_fps("1091500", 99)
            finally:
                live.TMP_DIR = old_tmp

    def test_optiscaler_log_auto_drs_parser(self):
        self.assertIsNone(sgsr3.parse_auto_drs("normal log without auto drs"))

        armed_log = "[12:00:01] [I] Auto-DRS: armed (target 40 fps, scale 1.50x..2.95x, cur 1.50x)\n"
        p_arm = sgsr3.parse_auto_drs(armed_log)
        self.assertEqual(p_arm["state"], "armed")
        self.assertEqual(p_arm["target_fps"], 40)
        self.assertEqual(p_arm["ratio"], 1.5)

        active_log = (
            armed_log
            + "[12:00:03] [I] Auto-DRS: active (target 40 fps, scale 1.50x..2.95x, cur 1.50x)\n"
            + "[12:00:05] [I] Auto-DRS: ratio 1.50x -> 1.65x (ewma 27.8 ms, target 25.0 ms)\n"
        )
        p_act = sgsr3.parse_auto_drs(active_log)
        self.assertEqual(p_act["state"], "active")
        self.assertEqual(p_act["target_fps"], 40)
        self.assertEqual(p_act["ratio"], 1.65)
        self.assertAlmostEqual(p_act["fps"], 36.0, places=1)

        static_log = active_log + "[12:00:10] [I] Auto-DRS: game static (not polling DRS)\n"
        p_st = sgsr3.parse_auto_drs(static_log)
        self.assertEqual(p_st["state"], "game_static")
        self.assertEqual(p_st["reason"], "not polling DRS")

        # End-to-end through log_summary()
        with tempfile.TemporaryDirectory() as td:
            lp = os.path.join(td, "OptiScaler.log")
            with open(lp, "w", encoding="utf-8") as f:
                f.write(active_log)
            summ = sgsr3.log_summary(lp)
            self.assertIsNotNone(summ["auto_drs"])
            self.assertEqual(summ["auto_drs"]["state"], "active")
            self.assertAlmostEqual(summ["auto_drs"]["fps"], 36.0, places=1)


class Test3xSrAndGffeHist(unittest.TestCase):
    def test_qsr_3x_hidden_on_pkg48_and_shown_on_pkg49(self):
        with tempfile.TemporaryDirectory() as td:
            # Older package (e.g. Package 48 sr.wpack without qsr_m3x/qsr_l3x) -> gracefully hidden!
            nx48, _, _, _, _ = _make_nx(
                td, graphs=npu_extra.SR_GRAPHS,
                wpack_bytes=b"VWP2\x00cunny_4x32_540_d2s2\x00cunny_8x32_540_d2s2\x00",
            )
            ids48 = [m["id"] for m in nx48.sr_models()]
            self.assertEqual(ids48, ["enhance", "cunny", "cunny_hq"])
            self.assertFalse(nx48.sr_qsr_m3x_ready())
            self.assertFalse(nx48.sr_qsr_l3x_ready())

        with tempfile.TemporaryDirectory() as td:
            # Package 49 sockets present -> qsr_m3x ("3x Fast") and qsr_l3x ("3x Quality") appear and work live!
            nx49, _, _, _, _ = _make_nx(
                td, graphs=npu_extra.SR_GRAPHS,
                sockets=("fsr4npud_qsr_m3x_360_d2s3", "fsr4npud_qsr_l3x_360_d2s3"),
            )
            mods49 = nx49.sr_models()
            self.assertEqual([m["id"] for m in mods49], ["enhance", "cunny", "cunny_hq", "qsr_m3x", "qsr_l3x"])
            self.assertTrue(nx49.sr_qsr_m3x_ready())
            self.assertTrue(nx49.sr_qsr_l3x_ready())

            lo_m = nx49.apply("555", "%command%", sr="qsr_m3x", sr_in_res="360p")
            self.assertIn("VELA_NPUSR_MODEL=qsr_m3x", lo_m)
            self.assertIn("VELA_NPUSR_IN_RES=360p", lo_m)
            sr_ini = _read(nx49.live_sr_path("555"))
            self.assertIn("sr=qsr_m3x\n", sr_ini)
            self.assertIn("in_res=360p\n", sr_ini)

            lo_l = nx49.apply("555", lo_m, sr="qsr_l3x")
            self.assertIn("VELA_NPUSR_MODEL=qsr_l3x", lo_l)
            self.assertIn("sr=qsr_l3x\n", _read(nx49.live_sr_path("555")))

    def test_gffe_hist_written_for_zerolag_latency(self):
        with tempfile.TemporaryDirectory() as td:
            nx, _, _, _, _ = _make_nx(td, graphs=npu_extra.FG_GRAPHS)
            # Zero-Lag (latency=1 / zerolag) -> gffe_hist=1
            lo1 = nx.apply("888", "%command%", fg=True, fg_latency="zerolag")
            ini_zl = _read(nx.live_fg_path("888"))
            self.assertIn("fg_latency=zerolag\n", ini_zl)
            self.assertIn("gffe_hist=1\n", ini_zl)

            # Fast (~8 ms, microlag) -> gffe_hist=0
            nx.apply("888", lo1, fg=True, fg_latency="microlag")
            ini_ml = _read(nx.live_fg_path("888"))
            self.assertIn("fg_latency=microlag\n", ini_ml)
            self.assertIn("gffe_hist=0\n", ini_ml)

            # Direct write_live_fg with integer latency=1 also writes gffe_hist=1
            nx.write_live_fg("888", True, latency=1)
            self.assertIn("gffe_hist=1\n", _read(nx.live_fg_path("888")))


class TestV0350ReleaseParityAndHygiene(unittest.TestCase):
    NEW_KEYS = (
        "npu_extra.fg.engineLabel",
        "npu_extra.fg.engineAuto",
        "npu_extra.fg.engineAutoNote",
        "npu_extra.fg.engineNpu",
        "npu_extra.fg.engineNpuNote",
        "npu_extra.fg.engineQcomBm",
        "npu_extra.fg.engineQcomBmNote",
        "npu_extra.fg.engineQcomHybrid",
        "npu_extra.fg.engineQcomHybridNote",
        "npu_extra.vrs.label",
        "npu_extra.vrs.off",
        "npu_extra.vrs.balanced",
        "npu_extra.vrs.performance",
        "npu_extra.vrs.hint",
        "npu_extra.vrs.restartNote",
        "drs.label",
        "drs.hint",
        "drs.statusActiveFps",
        "drs.statusActive",
        "drs.statusArmed",
        "drs.statusStatic",
        "drs.statusStaticNote",
        "npu_extra.sr.qsrM3x",
        "npu_extra.sr.qsrM3xTag",
        "npu_extra.sr.qsrL3x",
        "npu_extra.sr.qsrL3xTag",
    )

    def test_version_0_35_0_and_pkg_49_parity(self):
        pkg = _load_json(os.path.join(PLUGIN_DIR, "package.json"))
        self.assertEqual(pkg["version"], "0.35.0")
        strings_ts = _read(os.path.join(PLUGIN_DIR, "src", "strings.ts"))
        self.assertIn('export const VERSION = "0.35.0";', strings_ts)
        vj = _load_json(os.path.join(PLUGIN_DIR, "assets", "sgsr3", "VERSION.json"))
        self.assertEqual(vj["version"], "0.35.0")
        self.assertIn("package 49", vj["npu_system"].lower())
        self.assertEqual(npu_updater.TARGET_NPU_PKG, 49)
        self.assertEqual(npu_updater.REQUIRED_NPU_VER, 49)
        self.assertEqual(npu_updater.TARGET_RELEASE_TAG, "v0.35.0")

    def test_changelog_0_35_0_plain_human_language(self):
        cl = _read(os.path.join(REPO_R0101, "CHANGELOG.md"))
        self.assertIn("## 0.35.0 (2026-12-28)", cl)
        self.assertNotIn("## 0.34.2", cl)
        latest = re.split(r"(?m)^##\s+", cl)[1]
        self.assertNotIn("\u2014", latest)
        banned = (
            "VK_QCOM", "VK_KHR", "QAIRT", "HTP", "VTCM", "Crouton", "LDS",
            "DMA-buf", "Qmem", "SLC", "CivacPool", "REGISTER_MULTI_CONTEXTS",
            "INIT_ACCELERATION", "BlindHUD", "GFFE", "hysteresis", "sType",
            "0x1774", "sig=4", "shader", "Vulkan", "QNN", "sysext", "FastRPC",
            "C++", "install-vela-npu.sh",
        )
        for tok in banned:
            pat = rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])"
            self.assertIsNone(re.search(pat, latest, re.I), f"Banned jargon '{tok}' in 0.35.0 CHANGELOG")

    def test_11_locale_parity_and_no_jargon_or_emdash(self):
        en = _load_json(os.path.join(I18N_DIR, "en.json"))
        ph_rx = re.compile(r"\{(\w+)\}")
        for k in self.NEW_KEYS:
            val = en.get(k)
            self.assertTrue(isinstance(val, str) and val.strip(), f"Missing en.json key {k}")
            self.assertNotIn("\u2014", val)
            self.assertNotRegex(val, re.compile(r"\bspeed\b", re.I))
            for tok in ("vk_qcom", "vk_khr", "qairt", "htp", "vtcm", "crouton", "dma-buf", "gffe", "blindhud", "hysteresis"):
                self.assertNotIn(tok, val.lower())
        for loc in EXPECTED_LOCALES:
            data = _load_json(os.path.join(I18N_DIR, f"{loc}.json"))
            self.assertEqual(set(data.keys()), set(en.keys()), f"{loc}.json key drift")
            for k in self.NEW_KEYS:
                val = data[k]
                self.assertTrue(isinstance(val, str) and val.strip(), f"{loc}.json empty {k}")
                self.assertNotIn("\u2014", val, f"em-dash in {loc}.json {k}")
                self.assertEqual(sorted(ph_rx.findall(val)), sorted(ph_rx.findall(en[k])), f"placeholder drift in {loc}.json {k}")


if __name__ == "__main__":
    unittest.main()
