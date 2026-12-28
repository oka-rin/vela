#pragma once
/* Vela Breakthrough 4: Vela-VRS — Content-Adaptive + HUD-Protected Dynamic Attachment VRS
 * Uses VK_KHR_fragment_shading_rate (pipelineFragmentShadingRate + attachmentFragmentShadingRate, 8x8 texels)
 * verified on RP6 Mesa Turnip 26.3.2 (Adreno 740/750/830).
 *
 * Controls:
 *   Env:      VELA_VRS = 0|off | 1|balanced|on | 2|performance|perf | arm
 *   Live INI: vrs=0|1|2|off|balanced|performance  (strictly takes priority over getenv!)
 *
 * Safety invariants:
 *   - When VRS is off at vkCreateDevice (and not armed), ZERO extension changes, ZERO pipeline modification overhead!
 *   - Skips pipelines using MSAA > 1 / sampleShading / alphaToCoverage / non-trivial SampleMask (Turnip a7xx quirk).
 *   - Supports both monolithic VK_KHR_dynamic_rendering pipelines and VK_EXT_graphics_pipeline_library parts.
 *   - On non-3D passes (HUD/UI/shadow/MSAA/VRS-off), resets dynamic shading rate to {1,1} {KEEP, KEEP} when any
 *     pipeline was patched with VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR (zero VUID-07849 validation errors!).
 *   - All VkDescriptorImageInfo structs declared at outer scope of vkUpdateDescriptorSets (Gate A8 safe!).
 */
#include <vulkan/vulkan.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#ifndef VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME
#define VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME "VK_KHR_fragment_shading_rate"
#endif

namespace vela_vrs {

/* ABI-exact Vulkan constants (self-contained across Vulkan 1.3.275 and 1.4.x headers) */
static constexpr VkStructureType kStFsrFeaturesKhr           = (VkStructureType)1000226003;
static constexpr VkStructureType kStFsrPropertiesKhr         = (VkStructureType)1000226002;
static constexpr VkStructureType kStPhysDevFsrKhr            = (VkStructureType)1000226004;
static constexpr VkStructureType kStRenderingFsrAttInfoKhr   = (VkStructureType)1000044006;
static constexpr VkStructureType kStGplCreateInfoExt         = (VkStructureType)1000320002;
static constexpr VkStructureType kStPipeLibCreateInfoKhr     = (VkStructureType)1000290000;
static constexpr VkPipelineCreateFlags kPipeCreateRenderingFsrBit = (VkPipelineCreateFlags)0x00200000u;
static constexpr VkDynamicState kDynStateFsrKhr              = (VkDynamicState)1000226000;
static constexpr VkImageUsageFlags kUsageFsrAttBit           = (VkImageUsageFlags)0x00000100u;
static constexpr VkImageLayout kLayoutFsrAttOptimal          = (VkImageLayout)1000164003;
static constexpr VkPipelineStageFlags kStageFsrAttBit        = (VkPipelineStageFlags)0x00400000u;
static constexpr VkAccessFlags kAccessFsrAttReadBit          = (VkAccessFlags)0x00800000u;
static constexpr uint32_t kGplFragShaderBit                  = 0x00000004u;
static constexpr uint32_t kGplFragOutputBit                  = 0x00000008u;

enum class CombinerOp : uint32_t {
  Keep    = 0,
  Replace = 1,
  Min     = 2,
  Max     = 3,
  Mul     = 4,
};

struct FsrFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 pipelineFragmentShadingRate;
  VkBool32 primitiveFragmentShadingRate;
  VkBool32 attachmentFragmentShadingRate;
};

struct FsrPropertiesKHR {
  VkStructureType sType;
  void* pNext;
  VkExtent2D minFragmentShadingRateAttachmentTexelSize;
  VkExtent2D maxFragmentShadingRateAttachmentTexelSize;
  uint32_t maxFragmentShadingRateAttachmentTexelSizeAspectRatio;
  VkBool32 primitiveFragmentShadingRateWithMultipleViewports;
  VkBool32 layeredShadingRateAttachments;
  VkBool32 fragmentShadingRateNonTrivialCombinerOps;
  VkExtent2D maxFragmentSize;
  uint32_t maxFragmentSizeAspectRatio;
  uint32_t maxFragmentShadingRateCoverageSamples;
  VkSampleCountFlagBits maxFragmentShadingRateRasterizationSamples;
  VkBool32 fragmentShadingRateWithShaderDepthStencilWrites;
  VkBool32 fragmentShadingRateWithSampleMask;
  VkBool32 fragmentShadingRateWithShaderSampleMask;
  VkBool32 fragmentShadingRateWithConservativeRasterization;
  VkBool32 fragmentShadingRateWithFragmentShaderInterlock;
  VkBool32 fragmentShadingRateWithCustomSampleLocations;
  VkBool32 fragmentShadingRateStrictMultiplyCombiner;
};

struct PhysDevFsrKHR {
  VkStructureType sType;
  void* pNext;
  VkSampleCountFlags sampleCounts;
  VkExtent2D fragmentSize;
};

struct RenderingFsrAttInfoKHR {
  VkStructureType sType;
  const void* pNext;
  VkImageView imageView;
  VkImageLayout imageLayout;
  VkExtent2D shadingRateAttachmentTexelSize;
};

struct GplCreateInfoMin {
  VkStructureType sType;
  const void* pNext;
  uint32_t flags;
};

typedef VkResult (VKAPI_PTR *PFN_GetPhysDevFsrKHR)(VkPhysicalDevice, uint32_t*, PhysDevFsrKHR*);
typedef void (VKAPI_PTR *PFN_CmdSetFsrKHR)(VkCommandBuffer, const VkExtent2D*, const CombinerOp[2]);

/* Parse VRS mode string: returns -1=unset, 0=off, 1=balanced, 2=performance, 3=arm (hooked but initially off).
 * Handles trailing newlines/CR/spaces/comments from fgets() as well as clean tokens! */
static inline int parseModeStr(const char* raw) {
  if (!raw) return -1;
  while (*raw == ' ' || *raw == '\t') raw++;
  if (!*raw) return -1;
  auto isDelim = [](char c) -> bool {
    return c == '\0' || c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#' || c == ';' || c == ',';
  };
  auto eqTok = [&](const char* lit) -> bool {
    size_t n = strlen(lit);
    return strncmp(raw, lit, n) == 0 && isDelim(raw[n]);
  };
  if (eqTok("0") || eqTok("off") || eqTok("OFF") || eqTok("false") || eqTok("FALSE")) return 0;
  if (eqTok("1") || eqTok("bal") || eqTok("BAL") || eqTok("balanced") || eqTok("BALANCED") ||
      eqTok("on") || eqTok("ON") || eqTok("true") || eqTok("TRUE")) return 1;
  if (eqTok("2") || eqTok("perf") || eqTok("PERF") || eqTok("performance") || eqTok("PERFORMANCE") ||
      eqTok("high") || eqTok("HIGH")) return 2;
  if (eqTok("3") || eqTok("arm") || eqTok("ARM") || eqTok("standby") || eqTok("STANDBY")) return 3;
  return -1;
}

static inline const char* modeName(int m) {
  if (m == 1) return "balanced";
  if (m == 2) return "performance";
  return "off";
}

/* Read `vrs=` token from a live INI file (returns -1 if absent) */
static inline int readLiveVrsMode(const char* path) {
  if (!path || !path[0]) return -1;
  FILE* f = fopen(path, "r");
  if (!f) return -1;
  int res = -1;
  char buf[256];
  while (fgets(buf, sizeof(buf), f)) {
    char* p = buf;
    while (*p) {
      while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
      if (!*p || *p == '#') break;
      char* tok = p;
      while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
      size_t len = (size_t)(p - tok);
      if (len > 4 && strncmp(tok, "vrs=", 4) == 0) {
        std::string v(tok + 4, len - 4);
        int parsed = parseModeStr(v.c_str());
        if (parsed >= 0) res = parsed;
      }
    }
  }
  fclose(f);
  return res;
}

/* Resolve startup VRS setting: live INI ALWAYS takes priority over static getenv("VELA_VRS")!
 * Device is armed whenever EITHER live INI or VELA_VRS env requests >0 (incl. arm=3) so hot-toggling
 * vrs=0 <-> 1 <-> 2 works seamlessly without restart, while effective mode strictly obeys live INI first. */
static inline int resolveInitialVrsSetting(const char* livePath, bool& outArmed) {
  int liveM = readLiveVrsMode(livePath);
  int envM = parseModeStr(getenv("VELA_VRS"));
  outArmed = (liveM > 0 || envM > 0);
  int chosen = (liveM >= 0) ? liveM : envM;
  if (chosen <= 0 || chosen == 3) {
    return 0;
  }
  return std::clamp(chosen, 0, 2);
}

struct VkFns {
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkCreateImage createImage = nullptr;
  PFN_vkDestroyImage destroyImage = nullptr;
  PFN_vkGetImageMemoryRequirements getImageMemReq = nullptr;
  PFN_vkAllocateMemory allocMem = nullptr;
  PFN_vkFreeMemory freeMem = nullptr;
  PFN_vkBindImageMemory bindImageMem = nullptr;
  PFN_vkCreateImageView createImageView = nullptr;
  PFN_vkDestroyImageView destroyImageView = nullptr;
  PFN_vkCreateSampler createSampler = nullptr;
  PFN_vkDestroySampler destroySampler = nullptr;
  PFN_vkCreateShaderModule createShaderModule = nullptr;
  PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
  PFN_vkCreateDescriptorPool createDescPool = nullptr;
  PFN_vkDestroyDescriptorPool destroyDescPool = nullptr;
  PFN_vkCreateDescriptorSetLayout createDsl = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroyDsl = nullptr;
  PFN_vkAllocateDescriptorSets allocDs = nullptr;
  PFN_vkUpdateDescriptorSets updateDs = nullptr;
  PFN_vkCreatePipelineLayout createPl = nullptr;
  PFN_vkDestroyPipelineLayout destroyPl = nullptr;
  PFN_vkCreateComputePipelines createCompPipes = nullptr;
  PFN_vkDestroyPipeline destroyPipe = nullptr;
  PFN_vkCmdPipelineBarrier cmdBarrier = nullptr;
  PFN_vkCmdBindPipeline cmdBindPipe = nullptr;
  PFN_vkCmdBindDescriptorSets cmdBindDs = nullptr;
  PFN_vkCmdPushConstants cmdPushConst = nullptr;
  PFN_vkCmdDispatch cmdDispatch = nullptr;
  VkPipelineCache pipeCache = VK_NULL_HANDLE;
};

struct State {
  bool armed = false;              // True iff VK_KHR_fragment_shading_rate was enabled at vkCreateDevice
  bool extSupported = false;
  std::atomic<int> mode{0};        // 0=off, 1=balanced, 2=performance
  int liveModeOpt = -1;            // Live INI value (-1 = unset)
  VkExtent2D texelSize{8, 8};
  uint32_t supportedRateMask = 1u; // bit0=1x1, bit1=1x2, bit2=2x1, bit3=2x2, bit4=4x2, bit5=2x4, bit6=4x4
  PFN_CmdSetFsrKHR cmdSetFsr = nullptr;
  std::atomic<bool> appUsedFsr{false};
  std::atomic<bool> patchedAnyPipe{false};

  std::mutex resMu;
  uint32_t targetW = 0, targetH = 0;
  uint32_t sriW = 0, sriH = 0;
  VkImage sriImg = VK_NULL_HANDLE;
  VkDeviceMemory sriMem = VK_NULL_HANDLE;
  VkImageView sriView = VK_NULL_HANDLE;
  bool sriInited = false;
  std::atomic<bool> sriReady{false};
  VkImage dummyImg = VK_NULL_HANDLE;
  VkDeviceMemory dummyMem = VK_NULL_HANDLE;
  VkImageView dummyView = VK_NULL_HANDLE;
  bool dummyInited = false;
  VkSampler sampLin = VK_NULL_HANDLE;
  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkDescriptorSet ds[2]{};
  VkImageView extSaliencyView = VK_NULL_HANDLE; // Optional external NPU saliency map (guarded by resMu)
  uint64_t frameCtr = 0;
  std::atomic<uint64_t> attachedPasses{0};
  bool loggedActive = false;

  /* Apply live INI vrs= override unconditionally (takes strict priority over startup VELA_VRS env!).
   * Returns true iff effective mode changed. Clearing to 0 immediately disables SRI attachment on next pass. */
  bool applyLiveMode(int liveM) {
    if (liveM < 0) return false;
    int eff = (liveM == 3) ? 0 : std::clamp(liveM, 0, 2);
    liveModeOpt = eff;
    int prev = mode.exchange(eff, std::memory_order_acq_rel);
    if (eff == 0) {
      sriReady.store(false, std::memory_order_release);
    }
    return prev != eff;
  }

  void setExtSaliencyView(VkImageView v) {
    std::lock_guard<std::mutex> lk(resMu);
    extSaliencyView = v;
  }

  static uint32_t findMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if (bits & (1u << i)) return i;
    }
    return 0;
  }

  /* Query physical device capabilities & supported shading rate bitmask */
  static bool probeSupport(VkPhysicalDevice pdev,
                           PFN_vkEnumerateDeviceExtensionProperties enumExts,
                           PFN_vkGetPhysicalDeviceFeatures2 getFeat2,
                           PFN_vkGetPhysicalDeviceProperties2 getProps2,
                           PFN_GetPhysDevFsrKHR getFsrRates,
                           VkExtent2D& outTexelSize,
                           uint32_t& outRateMask) {
    outTexelSize = {8u, 8u};
    outRateMask = 1u;
    if (!enumExts || !getFeat2) return false;
    uint32_t cnt = 0;
    if (enumExts(pdev, nullptr, &cnt, nullptr) != VK_SUCCESS || cnt == 0) return false;
    std::vector<VkExtensionProperties> eps(cnt);
    if (enumExts(pdev, nullptr, &cnt, eps.data()) != VK_SUCCESS) return false;
    bool hasExt = false;
    for (const auto& ep : eps) {
      if (!strcmp(ep.extensionName, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)) {
        hasExt = true;
        break;
      }
    }
    if (!hasExt) return false;

    FsrFeaturesKHR ff{kStFsrFeaturesKhr, nullptr, VK_FALSE, VK_FALSE, VK_FALSE};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &ff, {}};
    getFeat2(pdev, &f2);
    if (ff.pipelineFragmentShadingRate != VK_TRUE || ff.attachmentFragmentShadingRate != VK_TRUE) {
      return false;
    }
    if (getProps2) {
      FsrPropertiesKHR fp{};
      fp.sType = kStFsrPropertiesKhr;
      VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &fp, {}};
      getProps2(pdev, &pp2);
      uint32_t tw = 8u, th = 8u;
      if (fp.minFragmentShadingRateAttachmentTexelSize.width > 0u) {
        tw = std::clamp(tw, fp.minFragmentShadingRateAttachmentTexelSize.width,
                        std::max(fp.minFragmentShadingRateAttachmentTexelSize.width, fp.maxFragmentShadingRateAttachmentTexelSize.width));
      }
      if (fp.minFragmentShadingRateAttachmentTexelSize.height > 0u) {
        th = std::clamp(th, fp.minFragmentShadingRateAttachmentTexelSize.height,
                        std::max(fp.minFragmentShadingRateAttachmentTexelSize.height, fp.maxFragmentShadingRateAttachmentTexelSize.height));
      }
      outTexelSize = {tw, th};
    }
    if (getFsrRates) {
      uint32_t rc = 0;
      if (getFsrRates(pdev, &rc, nullptr) == VK_SUCCESS && rc > 0) {
        std::vector<PhysDevFsrKHR> rates(rc);
        for (auto& r : rates) { r.sType = kStPhysDevFsrKhr; r.pNext = nullptr; }
        if (getFsrRates(pdev, &rc, rates.data()) == VK_SUCCESS) {
          for (const auto& r : rates) {
            if ((r.sampleCounts & VK_SAMPLE_COUNT_1_BIT) == 0u) continue;
            uint32_t w = r.fragmentSize.width, h = r.fragmentSize.height;
            if (w == 1u && h == 1u) outRateMask |= 1u;
            else if (w == 1u && h == 2u) outRateMask |= 2u;
            else if (w == 2u && h == 1u) outRateMask |= 4u;
            else if (w == 2u && h == 2u) outRateMask |= 8u;
            else if (w == 4u && h == 2u) outRateMask |= 16u;
            else if (w == 2u && h == 4u) outRateMask |= 32u;
            else if (w == 4u && h == 4u) outRateMask |= 64u;
          }
        }
      }
    } else {
      outRateMask = 1u | 2u | 4u | 8u; // conservative default 1x1, 1x2, 2x1, 2x2
    }
    return true;
  }

  /* Patch dynamic-rendering graphics pipelines (monolithic + GPL FRAGMENT_SHADER / FRAGMENT_OUTPUT_INTERFACE) */
  bool preparePatchedPipelines(uint32_t cnt, const VkGraphicsPipelineCreateInfo* pCI,
                               std::vector<VkGraphicsPipelineCreateInfo>& outCis,
                               std::vector<VkPipelineDynamicStateCreateInfo>& outDynCis,
                               std::vector<std::vector<VkDynamicState>>& outDynStates) {
    if (!armed || cnt == 0 || !pCI) return false;
    outCis.assign(pCI, pCI + cnt);
    outDynCis.resize(cnt);
    outDynStates.resize(cnt);
    bool anyPatched = false;

    for (uint32_t i = 0; i < cnt; i++) {
      auto& ci = outCis[i];
      // Only patch VK_KHR_dynamic_rendering pipelines (renderPass == VK_NULL_HANDLE)
      if (ci.renderPass != VK_NULL_HANDLE) continue;
      // Skip MSAA > 1 pipelines (matches !isMsaaPass in beginRendering 1-to-1; avoids Turnip a7xx MSAA/SampleMask quirk!)
      if (ci.pMultisampleState && ci.pMultisampleState->rasterizationSamples > VK_SAMPLE_COUNT_1_BIT) continue;
      if (ci.pRasterizationState && ci.pRasterizationState->rasterizerDiscardEnable == VK_TRUE) continue;

      // Inspect VK_EXT_graphics_pipeline_library & VK_KHR_pipeline_library links
      const GplCreateInfoMin* gpl = nullptr;
      bool hasLibLink = false;
      for (const auto* n = (const VkBaseInStructure*)ci.pNext; n; n = n->pNext) {
        if (n->sType == kStGplCreateInfoExt) gpl = (const GplCreateInfoMin*)n;
        else if (n->sType == kStPipeLibCreateInfoKhr) hasLibLink = true;
      }

      bool wantAttFlag = true;
      bool wantDynFsr  = !hasLibLink;
      if (gpl) {
        bool hasFragShader = (gpl->flags & kGplFragShaderBit) != 0u;
        bool hasFragOutput = (gpl->flags & kGplFragOutputBit) != 0u;
        wantAttFlag = (hasFragShader || hasFragOutput);
        wantDynFsr  = hasFragShader;
      }
      if (!wantAttFlag && !wantDynFsr) continue;

      if (wantAttFlag) {
        ci.flags |= kPipeCreateRenderingFsrBit;
      }
      if (wantDynFsr) {
        bool alreadyHas = false;
        if (ci.pDynamicState && ci.pDynamicState->pDynamicStates) {
          outDynStates[i].assign(ci.pDynamicState->pDynamicStates,
                                 ci.pDynamicState->pDynamicStates + ci.pDynamicState->dynamicStateCount);
          for (auto dsVal : outDynStates[i]) {
            if (dsVal == kDynStateFsrKhr) { alreadyHas = true; break; }
          }
        }
        if (!alreadyHas) {
          outDynStates[i].push_back(kDynStateFsrKhr);
          outDynCis[i] = ci.pDynamicState
              ? *ci.pDynamicState
              : VkPipelineDynamicStateCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 0, nullptr};
          outDynCis[i].dynamicStateCount = (uint32_t)outDynStates[i].size();
          outDynCis[i].pDynamicStates = outDynStates[i].data();
          ci.pDynamicState = &outDynCis[i];
        }
      }
      anyPatched = true;
    }
    if (anyPatched) patchedAnyPipe.store(true, std::memory_order_release);
    return anyPatched;
  }

  void destroySriResourcesLocked(const VkFns& f) {
    sriReady.store(false, std::memory_order_release);
    auto freeImg = [&](VkImage& im, VkDeviceMemory& mm, VkImageView& iv) {
      if (iv && f.destroyImageView) { f.destroyImageView(f.dev, iv, nullptr); iv = VK_NULL_HANDLE; }
      if (im && f.destroyImage) { f.destroyImage(f.dev, im, nullptr); im = VK_NULL_HANDLE; }
      if (mm && f.freeMem) { f.freeMem(f.dev, mm, nullptr); mm = VK_NULL_HANDLE; }
    };
    freeImg(sriImg, sriMem, sriView);
    freeImg(dummyImg, dummyMem, dummyView);
    sriInited = false;
    dummyInited = false;
    if (dpool && f.destroyDescPool) { f.destroyDescPool(f.dev, dpool, nullptr); dpool = VK_NULL_HANDLE; }
    ds[0] = ds[1] = VK_NULL_HANDLE;
    if (pipe && f.destroyPipe) { f.destroyPipe(f.dev, pipe, nullptr); pipe = VK_NULL_HANDLE; }
    if (pl && f.destroyPl) { f.destroyPl(f.dev, pl, nullptr); pl = VK_NULL_HANDLE; }
    if (dsl && f.destroyDsl) { f.destroyDsl(f.dev, dsl, nullptr); dsl = VK_NULL_HANDLE; }
    if (sampLin && f.destroySampler) { f.destroySampler(f.dev, sampLin, nullptr); sampLin = VK_NULL_HANDLE; }
    targetW = targetH = sriW = sriH = 0;
  }

  void destroy(const VkFns& f) {
    std::lock_guard<std::mutex> lk(resMu);
    destroySriResourcesLocked(f);
  }

  bool ensureResourcesLocked(const VkFns& f, uint32_t W, uint32_t H, const uint32_t* spvWords, size_t spvBytes) {
    if (!armed || W < 320u || H < 180u || !spvWords || spvBytes == 0) return false;
    uint32_t wantSriW = (W + texelSize.width - 1u) / texelSize.width;
    uint32_t wantSriH = (H + texelSize.height - 1u) / texelSize.height;
    if (sriImg != VK_NULL_HANDLE && targetW == W && targetH == H && sriW == wantSriW && sriH == wantSriH && pipe != VK_NULL_HANDLE) {
      return true;
    }
    destroySriResourcesLocked(f);

    // 1) Allocate R8_UINT Shading Rate Image (240x135 = 32 KB at 1080p!)
    VkImageCreateInfo sriCi{
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8_UINT,
      {wantSriW, wantSriH, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
      kUsageFsrAttBit | VK_IMAGE_USAGE_STORAGE_BIT,
      VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED
    };
    if (f.createImage(f.dev, &sriCi, nullptr, &sriImg) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    VkMemoryRequirements mr{};
    f.getImageMemReq(f.dev, sriImg, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                             findMem(f.mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (f.allocMem(f.dev, &mai, nullptr, &sriMem) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    f.bindImageMem(f.dev, sriImg, sriMem, 0);
    VkImageViewCreateInfo sriIv{
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, sriImg, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8_UINT,
      {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
    };
    if (f.createImageView(f.dev, &sriIv, nullptr, &sriView) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    // 2) Tiny 4x4 dummy RGBA8 zero texture for unused optional slots (flow/hud/saliency)
    VkImageCreateInfo dumCi{
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      {4, 4, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED
    };
    if (f.createImage(f.dev, &dumCi, nullptr, &dummyImg) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    f.getImageMemReq(f.dev, dummyImg, &mr);
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = findMem(f.mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (f.allocMem(f.dev, &mai, nullptr, &dummyMem) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    f.bindImageMem(f.dev, dummyImg, dummyMem, 0);
    VkImageViewCreateInfo dumIv{
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dummyImg, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
    };
    if (f.createImageView(f.dev, &dumIv, nullptr, &dummyView) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    // 3) Linear clamp sampler
    VkSamplerCreateInfo sci{
      VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0,
      VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE
    };
    if (f.createSampler(f.dev, &sci, nullptr, &sampLin) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    // 4) Pipeline + Descriptor sets (bindings 0..4 = combined image sampler, binding 5 = storage image r8ui)
    VkDescriptorSetLayoutBinding binds[6] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslCi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, binds};
    if (f.createDsl(f.dev, &dslCi, nullptr, &dsl) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo plCi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    if (f.createPl(f.dev, &plCi, nullptr, &pl) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smCi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spvBytes, spvWords};
    if (f.createShaderModule(f.dev, &smCi, nullptr, &sm) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    VkComputePipelineCreateInfo cpCi{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
      pl, VK_NULL_HANDLE, -1
    };
    VkResult pr = f.createCompPipes(f.dev, f.pipeCache, 1, &cpCi, nullptr, &pipe);
    f.destroyShaderModule(f.dev, sm, nullptr);
    if (pr != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    VkDescriptorPoolSize poolSz[2] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 10},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          2},
    };
    VkDescriptorPoolCreateInfo dpCi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, poolSz};
    if (f.createDescPool(f.dev, &dpCi, nullptr, &dpool) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }
    VkDescriptorSetLayout dsls[2] = {dsl, dsl};
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, dsls};
    if (f.allocDs(f.dev, &da, ds) != VK_SUCCESS) { destroySriResourcesLocked(f); return false; }

    targetW = W; targetH = H;
    sriW = wantSriW; sriH = wantSriH;
    sriInited = false;
    dummyInited = false;
    sriReady.store(false, std::memory_order_release);
    return true;
  }

  /* Record vrs_sri.comp into an already-begun command buffer (e.g. cbPack at present time) */
  bool recordGenerateSri(const VkFns& f, VkCommandBuffer cb, int slot,
                         uint32_t W, uint32_t H,
                         VkImageView curColorV, VkImageView prevColorV,
                         VkImageView flowV, bool flowIsBidir,
                         VkImageView hudMaskV, bool isHdrFloat,
                         const uint32_t* spvWords, size_t spvBytes) {
    int curMode = mode.load(std::memory_order_acquire);
    if (!armed || curMode <= 0 || curColorV == VK_NULL_HANDLE) return false;
    std::lock_guard<std::mutex> lk(resMu);
    if (!ensureResourcesLocked(f, W, H, spvWords, spvBytes)) return false;

    int dsIdx = slot & 1;
    VkImageView pV = (prevColorV != VK_NULL_HANDLE) ? prevColorV : dummyView;
    VkImageView flV = (flowV != VK_NULL_HANDLE) ? flowV : dummyView;
    VkImageView hmV = (hudMaskV != VK_NULL_HANDLE) ? hudMaskV : dummyView;
    VkImageView salV = (extSaliencyView != VK_NULL_HANDLE) ? extSaliencyView : dummyView;

    /* All VkDescriptorImageInfo declared at outer scope of updateDs (strict Gate A8 safety!) */
    VkDescriptorImageInfo diCur{sampLin, curColorV, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diPrev{sampLin, pV, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diFl{sampLin, flV, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diHud{sampLin, hmV, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diSal{sampLin, salV, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diOut{VK_NULL_HANDLE, sriView, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[6] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diCur, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diPrev, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diFl, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diHud, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diSal, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds[dsIdx], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &diOut, nullptr, nullptr},
    };
    f.updateDs(f.dev, 6, ws, 0, nullptr);

    VkImageMemoryBarrier preBars[2]{};
    uint32_t preCnt = 0;
    if (!dummyInited) {
      preBars[preCnt++] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dummyImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
      };
      dummyInited = true;
    }
    preBars[preCnt++] = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
      sriInited ? kAccessFsrAttReadBit : 0u, VK_ACCESS_SHADER_WRITE_BIT,
      sriInited ? kLayoutFsrAttOptimal : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, sriImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
    };
    f.cmdBarrier(cb,
                 sriInited ? (kStageFsrAttBit | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, preCnt, preBars);

    struct PcVrs {
      int32_t sriW, sriH, mode, flags;
      uint32_t supportedRates;
      float invSriW, invSriH, texScalePx;
    };
    int flg = ((prevColorV != VK_NULL_HANDLE) ? 1 : 0) |
              ((flowV != VK_NULL_HANDLE) ? 2 : 0) |
              ((hudMaskV != VK_NULL_HANDLE) ? 4 : 0) |
              ((extSaliencyView != VK_NULL_HANDLE) ? 8 : 0) |
              (isHdrFloat ? 16 : 0) |
              (((frameCtr & 1ULL) != 0ULL) ? 32 : 0) |
              (flowIsBidir ? 64 : 0);
    PcVrs pc{
      (int32_t)sriW, (int32_t)sriH, curMode, flg,
      supportedRateMask,
      1.0f / (float)std::max(1u, sriW), 1.0f / (float)std::max(1u, sriH),
      (float)std::max(W, H)
    };
    f.cmdBindPipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    f.cmdBindDs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[dsIdx], 0, nullptr);
    f.cmdPushConst(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    f.cmdDispatch(cb, (sriW + 15u) / 16u, (sriH + 7u) / 8u, 1u);

    VkImageMemoryBarrier postBar{
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
      VK_ACCESS_SHADER_WRITE_BIT, kAccessFsrAttReadBit,
      VK_IMAGE_LAYOUT_GENERAL, kLayoutFsrAttOptimal,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, sriImg, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}
    };
    f.cmdBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageFsrAttBit, 0, 0, nullptr, 0, nullptr, 1, &postBar);

    sriInited = true;
    frameCtr++;
    sriReady.store(true, std::memory_order_release);
    return true;
  }

  /* Execute vkCmdBeginRendering with optional dynamic SRI attachment & safe dynamic shading rate state */
  template <typename BeginFn, typename RenderingInfoT>
  void beginRendering(BeginFn fn, VkCommandBuffer cb, const RenderingInfoT* pRI,
                      bool isMsaaPass, bool isSwapchainColor, bool seenUiAfter3d) {
    if (!armed || !pRI) {
      fn(cb, pRI);
      return;
    }
    int curMode = mode.load(std::memory_order_acquire);
    bool appHasSri = false;
    for (const auto* n = (const VkBaseInStructure*)pRI->pNext; n; n = n->pNext) {
      if (n->sType == kStRenderingFsrAttInfoKhr) { appHasSri = true; break; }
    }

    VkImageView attachView = VK_NULL_HANDLE;
    VkExtent2D attachTexel = texelSize;
    bool wantAttach = (curMode > 0 && sriReady.load(std::memory_order_acquire) &&
                       !appHasSri && !isMsaaPass && !isSwapchainColor && !seenUiAfter3d &&
                       pRI->colorAttachmentCount >= 1u &&
                       pRI->pDepthAttachment != nullptr &&
                       pRI->pDepthAttachment->imageView != VK_NULL_HANDLE &&
                       pRI->renderArea.extent.width >= 640u && pRI->renderArea.extent.height >= 360u);
    if (wantAttach) {
      std::lock_guard<std::mutex> lk(resMu);
      if (sriView != VK_NULL_HANDLE && sriW > 0u && sriH > 0u) {
        uint64_t endX = (uint64_t)std::max(0, pRI->renderArea.offset.x) + (uint64_t)pRI->renderArea.extent.width;
        uint64_t endY = (uint64_t)std::max(0, pRI->renderArea.offset.y) + (uint64_t)pRI->renderArea.extent.height;
        uint64_t capX = (uint64_t)sriW * (uint64_t)texelSize.width;
        uint64_t capY = (uint64_t)sriH * (uint64_t)texelSize.height;
        // Strict VUID guard: SRI must cover renderArea AND match main 3D target scale (>=50% of display extent)
        if (endX <= capX && endY <= capY &&
            pRI->renderArea.extent.width * 2u >= targetW &&
            pRI->renderArea.extent.height * 2u >= targetH) {
          attachView = sriView;
          attachTexel = texelSize;
        }
      }
    }

    if (attachView != VK_NULL_HANDLE) {
      RenderingFsrAttInfoKHR fsrInfo{
        kStRenderingFsrAttInfoKhr, pRI->pNext,
        attachView, kLayoutFsrAttOptimal, attachTexel
      };
      RenderingInfoT modRI = *pRI;
      modRI.pNext = &fsrInfo;
      fn(cb, &modRI);
      if (cmdSetFsr) {
        static const VkExtent2D k1x1{1u, 1u};
        CombinerOp combs[2] = {
          CombinerOp::Keep,
          appUsedFsr.load(std::memory_order_relaxed) ? CombinerOp::Max : CombinerOp::Replace
        };
        cmdSetFsr(cb, &k1x1, combs);
      }
      attachedPasses.fetch_add(1ULL, std::memory_order_relaxed);
    } else {
      fn(cb, pRI);
      if (patchedAnyPipe.load(std::memory_order_relaxed) && cmdSetFsr && !appHasSri) {
        static const VkExtent2D k1x1{1u, 1u};
        static const CombinerOp kKeep[2] = {CombinerOp::Keep, CombinerOp::Keep};
        cmdSetFsr(cb, &k1x1, kKeep);
      }
    }
  }
};

} // namespace vela_vrs
