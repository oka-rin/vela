// Standalone host unit & closed-loop simulation test for Vela Fsr4NpuDebounce and VelaAutoDrs.
// Build on Windows (MSVC):
//   cl /std:c++20 /EHsc /W4 /WX /I<OPTI>/OptiScaler/upscalers/sgsr3 vela_autodrs_test.cpp
// Build on Linux (Clang/GCC):
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I<OPTI>/OptiScaler/upscalers/sgsr3 vela_autodrs_test.cpp -o /tmp/vela_autodrs_test
#define VELA_AUTODRS_CORE_ONLY 1
#include "Fsr4NpuDebounce.h"
#include "VelaAutoDrs.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (cond)                                                                                                      \
        {                                                                                                              \
            ++g_passed;                                                                                                \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            ++g_failed;                                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                                       \
        }                                                                                                              \
    } while (0)

static void TestNpuDebounce()
{
    Fsr4NpuDebounce db;
    uint64_t t = 1000;

    // 1. Initial exact mode logs immediately.
    CHECK(db.OnMessage("Vela NPU: on, exact", true, t), "initial exact emitted");
    CHECK(db.EmittedMode() == Fsr4NpuDebounce::Mode::Exact, "emitted mode is Exact");

    // 2. Reproduce Ghost of Tsushima (VELA-BAYU7J / VELA-7YBZEU): 50 reset=true cuts flipping async -> exact 1 frame apart.
    int emittedAsync = 0;
    int emittedExactDup = 0;
    for (int cut = 0; cut < 50; ++cut)
    {
        t += 25;
        if (db.OnMessage("Vela NPU: on, async", true, t))
            ++emittedAsync;
        if (db.OnFrame(t, true))
            ++emittedAsync;
        t += 25;
        if (db.OnMessage("Vela NPU: on, exact", true, t))
            ++emittedExactDup;
        if (db.OnFrame(t, true))
            ++emittedAsync;
    }
    CHECK(emittedAsync == 0, "0 spurious async flips across 50 camera cuts");
    CHECK(emittedExactDup == 0, "0 duplicate exact flips across 50 camera cuts");
    CHECK(!db.HasPendingAsync(), "no stale pending async after exact recovery");

    // 3. Genuine persistent async while npuexact=1 flushes after kAsyncHoldFrames (16 frames).
    t += 16;
    CHECK(!db.OnMessage("Vela NPU: on, async", true, t), "initial async deferred under exactPreferred");
    bool flushedEarly = false;
    for (uint32_t f = 1; f < Fsr4NpuDebounce::kAsyncHoldFrames; ++f)
    {
        t += 16; // 15 * 16 = 240 ms < 500 ms
        if (db.OnFrame(t, true))
            flushedEarly = true;
    }
    CHECK(!flushedEarly, "async did not flush before 16 frames / 500 ms");
    t += 16;
    CHECK(db.OnFrame(t, true), "persistent async flushes on frame 16");
    CHECK(db.EmittedMode() == Fsr4NpuDebounce::Mode::Async, "emitted mode transitioned to Async");
    CHECK(!db.OnMessage("Vela NPU: on, async", true, t + 16), "duplicate async suppressed");

    // 4. Explicit user npuexact=0 emits async immediately with zero delay.
    db.Reset();
    CHECK(db.OnMessage("Vela NPU: on, exact", true, t), "exact after reset");
    CHECK(db.OnMessage("Vela NPU: on, async", false, t + 16), "npuexact=0 emits async immediately");
    CHECK(db.EmittedMode() == Fsr4NpuDebounce::Mode::Async, "mode is Async after npuexact=0");
    CHECK(db.OnMessage("Vela NPU: on, exact", true, t + 32), "switching back to exact emits immediately");

    // 5. Fallback, off, and telemetry lines always pass through immediately.
    CHECK(db.OnMessage("Vela NPU: fallback size, GPU path", true, t + 48), "fallback always emitted");
    CHECK(db.EmittedMode() == Fsr4NpuDebounce::Mode::Fallback, "mode is Fallback");
    CHECK(db.OnMessage("Vela NPU: 600 frames, HTP 3.10 ms, fallbacks 0", true, t + 64), "stats always emitted");
    CHECK(db.OnMessage("Vela NPU: off", true, t + 80), "off always emitted");
    CHECK(db.EmittedMode() == Fsr4NpuDebounce::Mode::Off, "mode is Off");
}

static void TestAutoDrsDefaultOffAndPollingDetection()
{
    VelaAutoDrs::Controller ctl;
    CHECK(!ctl.IsEnabled(), "Auto-DRS default off");
    CHECK(!ctl.CurrentRatio().has_value(), "CurrentRatio empty when off");

    VelaAutoDrs::Bounds b {};
    CHECK(!ctl.ComputeBounds(1920, 1080, 2, b), "ComputeBounds false when off");

    // 1. Static game (1 startup query at frame 0, then 120 gameplay frames without polling).
    auto cfg = ctl.Configure(40, 1.5f, 3.0f, false);
    CHECK(cfg.statusChanged && cfg.status == VelaAutoDrs::Status::Armed, "Armed on enable");
    (void) ctl.OnQuery(1920, 1080); // startup query at evalFrames=0 (ignored for runtime polling)
    bool sawStatic = false;
    const char* staticReason = nullptr;
    for (int f = 0; f < 130; ++f)
    {
        auto r = ctl.OnEvaluate(35.0f, 1280, 720, 1920, 1080, true);
        if (r.statusChanged && r.status == VelaAutoDrs::Status::GameStatic)
        {
            sawStatic = true;
            staticReason = r.staticReason;
        }
        CHECK(!r.ratioChanged, "static game ratio never steps");
    }
    CHECK(sawStatic, "static game detected after 120 frames");
    CHECK(staticReason != nullptr && std::strcmp(staticReason, "not polling DRS") == 0,
          "static reason is 'not polling DRS'");
    CHECK(std::fabs(ctl.CurrentRatio().value() - 1.5f) < 1e-4f, "static game ratio stayed at 1.50");

    // 2. Late-starting DRS game promotes from GameStatic -> Active when runtime polling begins.
    bool promoted = false;
    for (int i = 0; i < 3; ++i)
    {
        (void) ctl.OnEvaluate(25.0f, 1280, 720, 1920, 1080, true);
        auto qr = ctl.OnQuery(1920, 1080);
        if (qr.statusChanged && qr.status == VelaAutoDrs::Status::Active)
            promoted = true;
    }
    CHECK(promoted && ctl.CurrentStatus() == VelaAutoDrs::Status::Active,
          "late-polling game promotes GameStatic -> Active");

    // 3. Game polling every frame while completely ignoring returned dimensions.
    ctl.ResetForTest();
    ctl.Configure(60, 1.5f, 3.0f, false);
    for (int f = 0; f < 8; ++f)
    {
        (void) ctl.OnEvaluate(16.0f, 1920, 1080, 1920, 1080, true);
        (void) ctl.OnQuery(1920, 1080);
    }
    CHECK(ctl.CurrentStatus() == VelaAutoDrs::Status::Active, "polling game enters Active");
    bool sawIgnoring = false;
    const char* ignoreReason = nullptr;
    for (int f = 0; f < 120; ++f)
    {
        (void) ctl.OnQuery(1920, 1080);
        auto r = ctl.OnEvaluate(25.0f, 1920, 1080, 1920, 1080, true); // stuck at 1920x1080 (1.0x)
        if (r.statusChanged && r.status == VelaAutoDrs::Status::GameStatic)
        {
            sawIgnoring = true;
            ignoreReason = r.staticReason;
        }
    }
    CHECK(sawIgnoring && ignoreReason != nullptr && std::strcmp(ignoreReason, "ignoring DRS response") == 0,
          "game ignoring DRS responses detected cleanly");
}

static void TestAutoDrsHysteresisAndOutliers()
{
    VelaAutoDrs::Controller ctl;
    ctl.Configure(40, 1.5f, 3.0f, false); // target = 25.0 ms, miss > 27.0 ms, headroom <= 20.5 ms

    // Bring to Active + finish warmup (12 frames) at comfortable 24.0 ms (deadband).
    for (int f = 0; f < 25; ++f)
    {
        auto r = ctl.OnEvaluate(24.0f, 1280, 720, 1920, 1080, true);
        (void) ctl.OnQuery(1920, 1080);
        CHECK(!r.ratioChanged, "no step during deadband warmup");
    }
    CHECK(ctl.CurrentStatus() == VelaAutoDrs::Status::Active, "Active after polling warmup");

    // 1. Outlier / loading-screen hitches (>250 ms) and duplicate calls (<1 ms) must be ignored.
    const float ewmaBefore = ctl.EwmaMs();
    for (int i = 0; i < 20; ++i)
    {
        auto r1 = ctl.OnEvaluate(600.0f, 1280, 720, 1920, 1080, true);
        auto r2 = ctl.OnEvaluate(0.2f, 1280, 720, 1920, 1080, true);
        CHECK(!r1.ratioChanged && !r2.ratioChanged, "outliers never trigger scaling");
    }
    CHECK(std::fabs(ctl.EwmaMs() - ewmaBefore) < 1e-4f, "EWMA immune to loading hitches & sub-ms duplicates");

    // 2. Short 2-frame spike does NOT trigger scale-down.
    auto s1 = ctl.OnEvaluate(32.0f, 1280, 720, 1920, 1080, true);
    auto s2 = ctl.OnEvaluate(32.0f, 1280, 720, 1920, 1080, true);
    auto s3 = ctl.OnEvaluate(24.0f, 1280, 720, 1920, 1080, true);
    CHECK(!s1.ratioChanged && !s2.ratioChanged && !s3.ratioChanged, "2-frame transient spike does not scale down");

    // 3. Sustained >108% frametime triggers exact +5% scale-down after 3 consecutive EWMA-missed frames.
    // Settle EWMA back to 24.0 ms first.
    for (int i = 0; i < 20; ++i)
        (void) ctl.OnEvaluate(24.0f, 1280, 720, 1920, 1080, true);

    int framesOverLimit = 0;
    bool steppedDown = false;
    float steppedRatio = 0.0f;
    for (int i = 0; i < 20; ++i)
    {
        auto r = ctl.OnEvaluate(32.0f, 1280, 720, 1920, 1080, true);
        if (ctl.EwmaMs() > 25.0f * 1.08f)
            ++framesOverLimit;
        if (r.ratioChanged)
        {
            steppedDown = true;
            steppedRatio = r.newRatio;
            break;
        }
    }
    CHECK(steppedDown, "sustained miss triggers scale-down");
    CHECK(framesOverLimit == 3, "scale-down triggers on exact 3rd consecutive missed EWMA frame");
    CHECK(std::fabs(steppedRatio - 1.5f * 1.05f) < 1e-4f, "scale-down step is exact +5% (1.575x)");

    // 4. Slow scale-up requires 25 consecutive frames with >=18% headroom (<=20.5 ms), step -3%.
    // First wait out the 4-frame settle cooldown + drive EWMA into deadband (22.0 ms -> > 20.5 ms).
    for (int i = 0; i < 30; ++i)
    {
        auto r = ctl.OnEvaluate(22.0f, 1220, 686, 1920, 1080, true);
        CHECK(!r.ratioChanged, "deadband (88% target) holds steady without pumping");
    }
    // Now feed ample headroom (16.0 ms = 64% target) and count frames with EWMA <= 20.5 ms.
    int headroomCount = 0;
    bool steppedUp = false;
    float upRatio = 0.0f;
    for (int i = 0; i < 40; ++i)
    {
        auto r = ctl.OnEvaluate(16.0f, 1220, 686, 1920, 1080, true);
        if (ctl.EwmaMs() <= 25.0f * 0.82f)
            ++headroomCount;
        if (r.ratioChanged)
        {
            steppedUp = true;
            upRatio = r.newRatio;
            break;
        }
    }
    CHECK(steppedUp, "sustained >=18% headroom triggers slow scale-up");
    CHECK(headroomCount == 25, "scale-up triggers on exact 25th consecutive headroom frame");
    CHECK(std::fabs(upRatio - (1.5f * 1.05f * 0.97f)) < 1e-4f, "scale-up step is exact -3%");
}

static void TestClosedLoopNoOscillationAndFsr4Safety()
{
    VelaAutoDrs::Controller ctl;
    ctl.Configure(40, 1.5f, 3.0f, false); // Target 40 FPS = 25.0 ms

    // Verify FSR 4 max render sizing covers full [1.5, 2.95] range even if game starts at 960x540 (2.0x).
    uint32_t fsr4MaxW = 0, fsr4MaxH = 0;
    ctl.ComputeFsr4MaxRender(960, 540, 1920, 1080, fsr4MaxW, fsr4MaxH);
    CHECK(fsr4MaxW == 1280 && fsr4MaxH == 720, "FSR 4 maxRenderSize covers drs_min_scale=1.5 (1280x720)");

    // Startup query at evalFrames=0 must report ceiling max = 1280x720.
    VelaAutoDrs::Bounds initB {};
    CHECK(ctl.ComputeBounds(1920, 1080, 2, initB), "startup ComputeBounds succeeds");
    CHECK(initB.maxW == 1280 && initB.maxH == 720, "startup Max = 1280x720 for RT pre-allocation");

    // Closed-loop synthetic GPU simulation across 4 workload phases with +/-4% deterministic jitter.
    uint32_t rw = 1280, rh = 720;
    int heavyPhaseReversals = 0;
    int lastHeavyDir = 0;
    bool allBoundsValid = true;
    bool allFsr4Safe = true;
    bool allFitMaxRender = true;
    float heavyRatioEnd = 0.0f;
    float extremeRatioEnd = 0.0f;
    float recoveryRatioEnd = 0.0f;

    for (int frame = 0; frame < 2600; ++frame)
    {
        // Scene GPU cost at 1.0x native (in ms):
        //   0..499:    Light   (1.5x -> ~17 ms)
        //   500..1099: Heavy   (1.5x -> ~36 ms, converges around ~1.9x -> ~24 ms)
        //   1100..1599: Extreme (1.5x -> ~85 ms, hits 2.95x FSR4 NPU cap)
        //   1600..2599: Light   (recovers smoothly back to 1.5x)
        const float nativeGpuMs = (frame < 500)    ? 29.0f
                                  : (frame < 1100) ? 72.0f
                                  : (frame < 1600) ? 185.0f
                                                   : 29.0f;
        const float cpuFixedMs = 4.0f;
        const float ratioNow = 1920.0f / static_cast<float>(rw);
        const float jitter = 1.0f + 0.03f * std::sin(static_cast<float>(frame) * 1.7f);
        const float frameMs = (cpuFixedMs + nativeGpuMs / (ratioNow * ratioNow)) * jitter;

        auto er = ctl.OnEvaluate(frameMs, rw, rh, 1920, 1080, true);
        (void) ctl.OnQuery(1920, 1080);

        VelaAutoDrs::Bounds b {};
        if (!ctl.ComputeBounds(1920, 1080, 2, b))
        {
            allBoundsValid = false;
            break;
        }
        if (!(b.minW <= b.optW && b.optW <= b.maxW && b.minH <= b.optH && b.optH <= b.maxH))
            allBoundsValid = false;
        if ((1920.0 / static_cast<double>(b.optW)) >= 2.99 || (1920.0 / static_cast<double>(b.minW)) >= 2.99)
            allFsr4Safe = false;
        if (b.optW > fsr4MaxW || b.optH > fsr4MaxH)
            allFitMaxRender = false;

        // Track stability in steady-state portion of Heavy phase (frames 650..1099).
        if (frame >= 650 && frame < 1100 && er.ratioChanged)
        {
            const int dir = (er.newRatio > er.prevRatio) ? 1 : -1;
            if (lastHeavyDir != 0 && dir != lastHeavyDir)
                ++heavyPhaseReversals;
            lastHeavyDir = dir;
        }

        // Game adopts returned optimal resolution (typical 2-frame pipeline delay).
        rw = b.optW;
        rh = b.optH;

        if (frame == 1099)
            heavyRatioEnd = ctl.CurrentRatio().value();
        if (frame == 1599)
            extremeRatioEnd = ctl.CurrentRatio().value();
        if (frame == 2599)
            recoveryRatioEnd = ctl.CurrentRatio().value();
    }

    CHECK(allBoundsValid, "Min <= Optimal <= Max invariant held across all 2600 frames");
    CHECK(allFsr4Safe, "FSR 4 NPU ratio strictly < 2.99x across all 2600 frames (zero UP graph reload)");
    CHECK(allFitMaxRender, "all Auto-DRS steps fit inside initial fsr4MaxRender (zero context recreate)");
    CHECK(heavyPhaseReversals == 0, "zero resolution pumping/oscillation during steady heavy scene");
    CHECK(heavyRatioEnd >= 1.75f && heavyRatioEnd <= 2.15f, "heavy scene converged cleanly around ~1.9x");
    CHECK(std::fabs(extremeRatioEnd - VelaAutoDrs::kFsr4NpuSafeMaxScale) < 0.01f,
          "extreme scene capped cleanly at FSR 4 NPU safe 2.95x");
    CHECK(std::fabs(recoveryRatioEnd - 1.50f) < 0.01f, "light scene recovered smoothly back to 1.50x");

    // Exhaustive resolution x rounding check for FSR 4 NPU < 2.99x guard.
    const uint32_t widths[] = { 3840, 2560, 1920, 1600, 1440, 1280, 960 };
    const uint32_t steps[] = { 2, 8, 16, 32, 64 };
    bool allResSafe = true;
    for (uint32_t w : widths)
    {
        for (uint32_t st : steps)
        {
            const uint32_t sw = VelaAutoDrs::ScaleDim(w, 3.0f, st, true, false);
            if (sw == 0 || (static_cast<double>(w) / static_cast<double>(sw)) >= 2.99)
                allResSafe = false;
        }
    }
    CHECK(allResSafe, "ScaleDim strictly < 2.99x across all display widths & round steps");

    // Live disable returns cleanly to Off.
    auto offR = ctl.Configure(0, 1.5f, 3.0f, false);
    CHECK(offR.statusChanged && offR.status == VelaAutoDrs::Status::Off && !ctl.IsEnabled(),
          "live disable drs_target_fps=0 cleanly turns Auto-DRS off");
}

int main()
{
    TestNpuDebounce();
    TestAutoDrsDefaultOffAndPollingDetection();
    TestAutoDrsHysteresisAndOutliers();
    TestClosedLoopNoOscillationAndFsr4Safety();

    std::printf("vela_autodrs_test: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
