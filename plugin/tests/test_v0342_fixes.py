"""Unit tests for Vela v0.34.2 Track 1 plugin improvements."""
import asyncio
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.join(HERE, "..")
REPO_R0101 = os.path.join(PLUGIN_DIR, "..")
PY_MODS = os.path.join(PLUGIN_DIR, "py_modules")
I18N_DIR = os.path.join(PLUGIN_DIR, "src", "i18n")
if PY_MODS not in sys.path:
    sys.path.insert(0, PY_MODS)

import device  # noqa: E402
import npu  # noqa: E402
import npu_updater  # noqa: E402
import profiles  # noqa: E402
import vela_launch  # noqa: E402

EXPECTED_LOCALES = ["de", "en", "es", "fr", "ja", "ko", "pt-BR", "ru", "uk", "zh-CN", "zh-TW"]


class _FakeResp(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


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
        spec = importlib.util.spec_from_file_location("_vela_main_v0342", os.path.join(PLUGIN_DIR, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_decky
    finally:
        if prev is None:
            sys.modules.pop("decky", None)
        else:
            sys.modules["decky"] = prev


class TestUnsupportedSocGate(unittest.TestCase):
    def _make_updater(self, td, chip_policy):
        payload = json.dumps({
            "tag_name": "v0.34.2",
            "assets": [
                {"name": "vela-npu-sysext-48.raw", "size": 160000000},
                {"name": "install-vela-npu.sh", "size": 14000},
            ],
        }).encode("utf-8")
        u = npu_updater.NpuUpdater(
            td,
            log=lambda *_: None,
            urlopen=lambda req, **kw: _FakeResp(payload),
            ext_release_path=os.path.join(td, "no-ext"),
            ext_raw_path=os.path.join(td, "no-raw"),
            helper_path=os.path.join(td, "no-helper"),
            home=os.path.join(td, "home"),
            rootless_check=lambda: False,
            chip_policy=chip_policy,
        )
        # Pre-seed remote cache so cached_has_update() & status() see pkg 48
        u._save_cache({"pkg": 48, "tag": "v0.34.2", "raw_size": 160000000, "checked_at": 1e12})
        return u

    def test_rp5_sd865_blocked_everywhere(self):
        rp5_pol = device.policy({"soc": None, "machine": "SM8250", "gpu": "Adreno 650"})
        self.assertFalse(rp5_pol["npu"])
        self.assertFalse(rp5_pol["fsr4"])

        for policy_arg in (rp5_pol, lambda: rp5_pol):
            with tempfile.TemporaryDirectory() as td:
                u = self._make_updater(td, policy_arg)
                st = u.status(refresh_remote=False)
                self.assertFalse(st["chip_supported"])
                self.assertEqual(st["chip_note"], rp5_pol["note"])
                self.assertIsNone(st["installed_pkg"])
                self.assertFalse(st["has_update"])
                self.assertFalse(u.cached_has_update())

                chk = u.check_npu_update(ttl=1)
                self.assertFalse(chk["has_update"])
                self.assertFalse(chk["checking"])
                self.assertFalse(chk["chip_supported"])

                res = u.start(password=None, game_running=False)
                self.assertEqual(res, {"ok": False, "error": "unsupported_chip"})
                self.assertEqual(u.status()["job"]["state"], "idle")

    def test_supported_chips_including_sm8750_pre_v79_allowed(self):
        sm8550_pol = device.policy({"soc": "SM8550"})
        sm8750_pre = device.policy({"soc": "SM8750"}, v79_dirs=())
        self.assertFalse(sm8750_pre["npu"])
        self.assertTrue(sm8750_pre["fsr4"])

        for policy_arg in (None, sm8550_pol, sm8750_pre, {"npu": False, "fg_npu": True}):
            with tempfile.TemporaryDirectory() as td:
                u = self._make_updater(td, policy_arg)
                st = u.status(refresh_remote=False)
                self.assertTrue(st["chip_supported"])
                self.assertTrue(st["has_update"])
                self.assertTrue(u.cached_has_update())
                self.assertEqual(u.start(password=None, game_running=False), {"ok": False, "need_password": True})


class TestErrorClassificationAndDetail(unittest.TestCase):
    def test_classify_error_dsp_mismatch_and_unsupported_chip(self):
        self.assertEqual(
            npu_updater.classify_error(
                "exit:1",
                ["systemd-sysext failed", "Vela NPU: FAILED - DSP shell version mismatch (0x80000416)"],
            ),
            "dsp_mismatch",
        )
        self.assertEqual(
            npu_updater.classify_error("exit:1", ["FastRPC init error 0x80000416"]),
            "dsp_mismatch",
        )
        self.assertEqual(
            npu_updater.classify_error("unsupported_chip", []),
            "unsupported_chip",
        )
        self.assertEqual(
            npu_updater.classify_error(
                "exit:1",
                ["Vela NPU: FAILED - NPU graphs are built for Snapdragon 8 Gen 2 or newer"],
            ),
            "unsupported_chip",
        )

    def test_extract_error_detail(self):
        lines = [
            "== 2. reading DSP shell",
            "ERROR: earlier warning",
            "Vela NPU: FAILED - DSP shell version mismatch (0x80000416) on this OS image",
            "Vela keeps running FSR 4 on the GPU.",
        ]
        self.assertEqual(
            npu_updater.extract_error_detail(lines),
            "DSP shell version mismatch (0x80000416) on this OS image",
        )
        self.assertEqual(
            npu_updater.extract_error_detail(["info", "ERROR: cannot open /dev/fastrpc-cdsp"]),
            "cannot open /dev/fastrpc-cdsp",
        )
        self.assertEqual(
            npu_updater.extract_error_detail(["ERROR download failed: timed out"]),
            "download failed: timed out",
        )
        long_msg = "x" * 260
        detail = npu_updater.extract_error_detail([f"Vela NPU: FAILED - {long_msg}"])
        self.assertEqual(len(detail), 200)
        self.assertIsNone(npu_updater.extract_error_detail(["== 1. downloading", "ok"]))

    def test_finish_populates_error_detail(self):
        with tempfile.TemporaryDirectory() as td:
            u = npu_updater.NpuUpdater(td, log=lambda *_: None)
            u._append_line("== 6. checking graphs")
            u._append_line("Vela NPU: FAILED - DSP shell version mismatch (0x80000416)")
            u._finish("error", "exit:1", 1)
            job = u.status()["job"]
            self.assertEqual(job["state"], "error")
            self.assertEqual(job["error_code"], "dsp_mismatch")
            self.assertEqual(job["error_detail"], "DSP shell version mismatch (0x80000416)")

            u._finish("ok", None, 0)
            self.assertIsNone(u.status()["job"]["error_detail"])


class TestSysextUninstallAndRefresh(unittest.TestCase):
    def test_uninstall_sysext_guards_and_worker(self):
        with tempfile.TemporaryDirectory() as td:
            completed = []
            script = b"#!/bin/sh\necho 'removing vela-npu extension'\nexit 0\n"
            u = npu_updater.NpuUpdater(
                td,
                log=lambda *_: None,
                urlopen=lambda req, **kw: _FakeResp(script),
                stage_dir=os.path.join(td, "stage"),
                on_complete=lambda st: completed.append(st),
            )
            self.assertEqual(u.uninstall_sysext(password="pw", game_running=True), {"ok": False, "error": "game_running"})
            self.assertEqual(u.uninstall_sysext(password=None, game_running=False), {"ok": False, "need_password": True})

            fake_proc = mock.Mock()
            fake_proc.stdin = io.StringIO()
            fake_proc.stdout = io.StringIO("Stopping vela-npu.service\nRemoved sysext\n")
            fake_proc.wait.return_value = 0

            with mock.patch.object(npu_updater.subprocess, "Popen", return_value=fake_proc) as popen_mock:
                u._run_uninstall_sysext_worker("armada")
                self.assertEqual(popen_mock.call_count, 1)
                cmd = popen_mock.call_args[0][0]
                self.assertEqual(cmd[:5], ["sudo", "-S", "-k", "-p", ""])
                self.assertEqual(cmd[5], "/bin/sh")

            st = u.status()
            self.assertEqual(st["job"]["state"], "ok")
            self.assertEqual(st["job"]["stage"], "uninstalling")
            self.assertEqual(completed, ["ok"])
            self.assertEqual(npu_updater._classify_stage("== 3. removing Vela NPU system extension"), "uninstalling")

    def test_uninstall_sysext_bad_password_and_invalid_script(self):
        with tempfile.TemporaryDirectory() as td:
            u_bad = npu_updater.NpuUpdater(
                td, log=lambda *_: None, urlopen=lambda req, **kw: _FakeResp(b"not a shell script"),
                stage_dir=os.path.join(td, "stage"),
            )
            u_bad._run_uninstall_sysext_worker("armada")
            self.assertEqual(u_bad.status()["job"]["state"], "error")
            self.assertEqual(u_bad.status()["job"]["error"], "invalid_uninstaller")

            script = b"#!/bin/sh\necho vela-npu\n"
            u_pw = npu_updater.NpuUpdater(
                td, log=lambda *_: None, urlopen=lambda req, **kw: _FakeResp(script),
                stage_dir=os.path.join(td, "stage"),
            )
            fake_proc = mock.Mock()
            fake_proc.stdin = io.StringIO()
            fake_proc.stdout = io.StringIO("sudo: 1 incorrect password attempt\n")
            fake_proc.wait.return_value = 1
            with mock.patch.object(npu_updater.subprocess, "Popen", return_value=fake_proc):
                u_pw._run_uninstall_sysext_worker("wrong")
            job = u_pw.status()["job"]
            self.assertEqual(job["state"], "error")
            self.assertEqual(job["error_code"], "bad_password")

    def test_on_npu_update_done_refreshes_chip_before_service_and_invalidates_cache(self):
        main_mod, _ = _load_main_module()
        with tempfile.TemporaryDirectory() as td:
            proc_file = os.path.join(td, "unix")
            gdir = os.path.join(td, "graphs")
            v79_dir = os.path.join(gdir, "v79")
            os.makedirs(gdir, exist_ok=True)
            with open(proc_file, "w", encoding="utf-8") as f:
                f.write("Num RefCount Protocol Flags Type St Inode Path\n")

            dev = {"soc": "SM8750", "gpu": "Adreno 830", "npu_arch": "v79"}
            chip = device.policy(dev, v79_dirs=(v79_dir,))
            self.assertFalse(chip["npu"])

            n = npu.Npu(td, td, td, log=lambda *_: None, proc_net_unix=proc_file,
                        systemctl=lambda u: "inactive", graph_dir=gdir, chip=chip)
            sv_before = n.service()
            self.assertFalse(sv_before["installed"])
            self.assertFalse(sv_before["running"])

            # Simulate NPU Package 48 finishing: v79 graph + active socket appear while cache is still hot (<30s)
            os.makedirs(v79_dir, exist_ok=True)
            with open(os.path.join(v79_dir, "nf4_k1h.bin"), "wb") as f:
                f.write(b"QNN")
            with open(os.path.join(gdir, "nf4_k1h.bin"), "wb") as f:
                f.write(b"QNN")
            with open(proc_file, "w", encoding="utf-8") as f:
                f.write(
                    "Num RefCount Protocol Flags Type St Inode Path\n"
                    "0: 00000002 00000000 00010000 0001 01 12345 @fsr4npud_nf4_k1h\n"
                )

            # Cached call still sees old state until _on_npu_update_done runs
            self.assertFalse(n.service()["running"])

            synced = []
            nx_stub = types.SimpleNamespace(
                chip=chip,
                _rt_cache={"123": (1.0, 42, {})},
                sync_manifests=lambda: synced.append("manifests"),
                ensure_live=lambda: synced.append("live"),
            )
            plugin_stub = types.SimpleNamespace(
                dev=dev,
                chip=chip,
                v75_dirs=(),
                v79_dirs=(v79_dir,),
                v81_dirs=(),
                npu=n,
                npu_extra=nx_stub,
            )
            main_mod.Plugin._on_npu_update_done(plugin_stub, "ok")

            self.assertTrue(plugin_stub.chip["npu"])
            self.assertTrue(n.chip["npu"])
            sv_after = n.service()
            self.assertTrue(sv_after["installed"])
            self.assertTrue(sv_after["running"])
            self.assertEqual(sv_after["unit_state"], "active")
            self.assertEqual(nx_stub._rt_cache, {})
            self.assertEqual(synced, ["manifests", "live"])

    def test_main_uninstall_npu_sysext_endpoint(self):
        main_mod, _ = _load_main_module()
        calls = []

        class FakeUpdater:
            def uninstall_sysext(self, password, game_running):
                calls.append((password, game_running))
                return {"ok": True, "mode": "uninstall_sysext"}

        p = main_mod.Plugin()
        p.npu_upd = FakeUpdater()
        with mock.patch.object(main_mod.gameutil, "running_appids", return_value=set()):
            res = asyncio.run(p.uninstall_npu_sysext("secret"))
        self.assertEqual(res, {"ok": True, "data": {"ok": True, "mode": "uninstall_sysext"}})
        self.assertEqual(calls, [("secret", False)])


class TestMachlatorHdrFix(unittest.TestCase):
    def test_is_machlator_launch_matrix(self):
        cases = [
            (["/home/u/.local/share/Steam/compatibilitytools.d/machlator/machlator", "waitforexitandrun", "/games/LOP.app"], True),
            (["/usr/bin/machlator", "run", "/games/foo"], True),
            (["/opt/Machlator-Nightly/run", "/games/App"], True),
            (["/opt/armada-proton/proton", "waitforexitandrun", "/games/LOP.exe"], False),
            (["/usr/bin/wine64", "/games/foo.exe"], False),
            (["/games/celeste/Celeste.bin.x86_64"], False),
            ([], False),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(vela_launch._is_machlator_launch(args), expected)

    def test_main_sets_disable_hdr_default_and_honors_override(self):
        mach_cmd = ["/home/u/.steam/compatibilitytools.d/machlator/machlator", "waitforexitandrun", "/games/App"]
        proton_cmd = ["/opt/armada-proton/proton", "waitforexitandrun", "/games/Game.exe"]

        # 1. Default Machlator launch -> sets GAMESCOPE_WSI_DISABLE_HDR=1
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(vela_launch, "keep_stderr", return_value=False), \
             mock.patch.object(vela_launch, "metalfx_env", return_value={}), \
             mock.patch.object(vela_launch, "plan", return_value=None), \
             mock.patch.object(vela_launch.os, "execvp") as exec_mock:
            vela_launch.main(mach_cmd)
            self.assertEqual(os.environ.get("GAMESCOPE_WSI_DISABLE_HDR"), "1")
            exec_mock.assert_called_once_with(mach_cmd[0], mach_cmd)

        # 2. Explicit GAMESCOPE_WSI_DISABLE_HDR=0 in env -> preserved
        with mock.patch.dict(os.environ, {"GAMESCOPE_WSI_DISABLE_HDR": "0"}, clear=True), \
             mock.patch.object(vela_launch, "keep_stderr", return_value=False), \
             mock.patch.object(vela_launch, "metalfx_env", return_value={}), \
             mock.patch.object(vela_launch, "plan", return_value=None), \
             mock.patch.object(vela_launch.os, "execvp") as exec_mock:
            vela_launch.main(mach_cmd)
            self.assertEqual(os.environ.get("GAMESCOPE_WSI_DISABLE_HDR"), "0")
            exec_mock.assert_called_once()

        # 3. Explicit GAMESCOPE_WSI_DISABLE_HDR=0 as leading Steam launch option -> preserved
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(vela_launch, "keep_stderr", return_value=False), \
             mock.patch.object(vela_launch, "metalfx_env", return_value={}), \
             mock.patch.object(vela_launch, "plan", return_value=None), \
             mock.patch.object(vela_launch.os, "execvp") as exec_mock:
            vela_launch.main(["GAMESCOPE_WSI_DISABLE_HDR=0", *mach_cmd])
            self.assertEqual(os.environ.get("GAMESCOPE_WSI_DISABLE_HDR"), "0")
            exec_mock.assert_called_once_with(mach_cmd[0], mach_cmd)

        # 4. Windows/Proton launch -> does NOT set GAMESCOPE_WSI_DISABLE_HDR
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(vela_launch, "keep_stderr", return_value=False), \
             mock.patch.object(vela_launch, "metalfx_env", return_value={}), \
             mock.patch.object(vela_launch, "plan", return_value=None), \
             mock.patch.object(vela_launch.os, "execvp") as exec_mock:
            vela_launch.main(proton_cmd)
            self.assertNotIn("GAMESCOPE_WSI_DISABLE_HDR", os.environ)
            exec_mock.assert_called_once()


class TestDeadSpaceProfile(unittest.TestCase):
    def test_dead_space_fresh_views_and_exe_mapping(self):
        self.assertTrue(profiles.fresh_views("1693980"))
        self.assertEqual(profiles.profile("1693980"), {"name": "Dead Space", "fresh_views": True})
        self.assertEqual(profiles.EXES.get("dead space.exe"), "1693980")
        profiles.link_shortcut("3999999999", "C:/Games/Dead Space/Dead Space.exe")
        try:
            self.assertTrue(profiles.fresh_views("3999999999"))
        finally:
            profiles.link_shortcut("3999999999", "")


class TestV0342ReleaseHygiene(unittest.TestCase):
    def test_new_i18n_keys_in_all_11_locales(self):
        required = (
            "npu_upd.unsupportedChip",
            "npu_upd.errDspMismatch",
            "npu_upd.errUnsupportedChip",
            "npu_upd.stage.uninstalling",
        )
        with open(os.path.join(I18N_DIR, "en.json"), encoding="utf-8") as f:
            en = json.load(f)
        for loc in EXPECTED_LOCALES:
            with open(os.path.join(I18N_DIR, f"{loc}.json"), encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(set(data.keys()), set(en.keys()), f"{loc}.json key mismatch")
            for k in required:
                self.assertTrue(isinstance(data.get(k), str) and data[k].strip(), f"{loc}: missing {k}")

    def test_version_parity(self):
        with open(os.path.join(PLUGIN_DIR, "package.json"), encoding="utf-8") as f:
            pkg = json.load(f)
        ver = pkg["version"]
        self.assertRegex(ver, r"^\d+\.\d+\.\d+$")
        with open(os.path.join(PLUGIN_DIR, "src", "strings.ts"), encoding="utf-8") as f:
            strings_ts = f.read()
        self.assertIn(f'export const VERSION = "{ver}";', strings_ts)
        with open(os.path.join(PLUGIN_DIR, "assets", "sgsr3", "VERSION.json"), encoding="utf-8") as f:
            vj = json.load(f)
        self.assertEqual(vj["version"], ver)

    def test_changelog_latest_plain_language(self):
        with open(os.path.join(PLUGIN_DIR, "package.json"), encoding="utf-8") as f:
            ver = json.load(f)["version"]
        with open(os.path.join(REPO_R0101, "CHANGELOG.md"), encoding="utf-8") as f:
            cl = f.read()
        self.assertRegex(cl, rf"(?m)^##\s+{re.escape(ver)}\b")
        latest = re.split(r"(?m)^##\s+", cl)[1]
        self.assertNotIn("\u2014", latest)
        for jargon in ("shader", "Vulkan", "QNN", "QAIRT", "HTP", "sysext", "FastRPC", "C++", "install-vela-npu.sh"):
            self.assertNotIn(jargon.lower(), latest.lower(), f"Jargon '{jargon}' found in latest changelog")


if __name__ == "__main__":
    unittest.main()
