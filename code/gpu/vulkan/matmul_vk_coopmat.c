/* 10.7 VK_KHR_cooperative_matrix 版（coopmat.comp）のホスト側。
 * matmul_vk.c との違いは、拡張と機能（f16、16 ビットのストレージ、Vulkan のメモリモデル）を
 * 有効にしてデバイスを作ること、A と B を f16 に変換して渡すこと、subgroup の大きさを指定することの 3 つ。
 *
 *   ./matmul_vk_coopmat [n ...]   coopmat.spv は MATMUL_VK_DIR から読む。n は 16 の倍数
 *
 * ビルド: cc -std=c17 -O2 matmul_vk_coopmat.c ../../common/matmul_ref.c ../../common/bench.c -lvulkan -lm
 * シェーダ: glslangValidator -V --target-env vulkan1.3 coopmat.comp -o coopmat.spv */
#include "../../common/bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "../../common/matmul_ref.h"

#define CHECK(e) do { VkResult r_ = (e); if (r_ != VK_SUCCESS) { \
    fflush(stdout), fprintf(stderr, "%s:%d: Vulkan error %d\n", __FILE__, __LINE__, r_); exit(1); } } while (0)

#define LOCAL_SIZE 64u      /* coopmat.comp の local_size_x */
#define TILE 16u            /* subgroup 1 つが担当する C のタイル */

struct variant {
    char name[32];
    uint32_t subgroup;      /* 0 なら指定しない */
    VkPipeline pipeline;
};

static VkInstance instance;
static VkPhysicalDevice phys;
static VkDevice device;
static VkQueue queue;
static uint32_t queue_family;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout pipeline_layout;
static VkDescriptorPool desc_pool;
static VkCommandPool cmd_pool;
static VkQueryPool query_pool;
static float timestamp_period;
static struct variant variants[4];
static int nvariants;
static uint32_t max_subgroup;       /* subgroup の大きさを指定できないときの、dispatch の見積もり用 */

struct buffer {
    VkBuffer buf;
    VkDeviceMemory mem;
};

static uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
            return i;
    fflush(stdout), fprintf(stderr, "no suitable memory type\n");
    exit(1);
}

static struct buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props)
{
    struct buffer b;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    CHECK(vkCreateBuffer(device, &bi, NULL, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
        .memoryTypeIndex = find_memory_type(req.memoryTypeBits, props),
    };
    CHECK(vkAllocateMemory(device, &ai, NULL, &b.mem));
    CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
    return b;
}

static void destroy_buffer(struct buffer *b)
{
    vkDestroyBuffer(device, b->buf, NULL);
    vkFreeMemory(device, b->mem, NULL);
}

static void *read_file(const char *path, size_t *len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    *len = (size_t)ftell(fp);
    rewind(fp);
    void *p = malloc(*len);
    if (fread(p, 1, *len, fp) != *len) { perror(path); exit(1); }
    fclose(fp);
    return p;
}

static int has_extension(const char *name)
{
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL);
    VkExtensionProperties *ext = malloc(n * sizeof *ext);
    vkEnumerateDeviceExtensionProperties(phys, NULL, &n, ext);
    int found = 0;
    for (uint32_t i = 0; i < n; i++)
        if (strcmp(ext[i].extensionName, name) == 0) found = 1;
    free(ext);
    return found;
}

/* bf16 と fp8 の要素型は新しい拡張の値なので、古いヘッダにはない。
 * 列挙子はマクロではないので、拡張の名前のマクロで有無を調べる */
#ifndef VK_KHR_shader_bfloat16
#define VK_COMPONENT_TYPE_BFLOAT16_KHR ((VkComponentTypeKHR)1000141000)
#endif
#ifndef VK_EXT_shader_float8
#define VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT ((VkComponentTypeKHR)1000491002)
#define VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT ((VkComponentTypeKHR)1000491003)
#endif

/* 要素型の名前。知らない値は数値のまま印字する */
static const char *component_name(VkComponentTypeKHR t)
{
    static char buf[4][24];
    static int next;
    switch ((uint32_t)t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR:   return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR:  return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR:  return "s32";
    case VK_COMPONENT_TYPE_SINT64_KHR:  return "s64";
    case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR:  return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
    case VK_COMPONENT_TYPE_UINT64_KHR:  return "u64";
    case VK_COMPONENT_TYPE_BFLOAT16_KHR:    return "bf16";
    case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "fp8e4m3";
    case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "fp8e5m2";
    default:
        next = (next + 1) % 4;
        snprintf(buf[next], sizeof buf[next], "?(%u)", (uint32_t)t);
        return buf[next];
    }
}

/* 使える行列の型と大きさを印字し、coopmat.comp の組み合わせ（16 × 16 × 16、f16 × f16 → f32）があるかを返す */
static int query_coopmat_properties(void)
{
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!get) return 0;
    uint32_t n = 0;
    CHECK(get(phys, &n, NULL));
    VkCooperativeMatrixPropertiesKHR *p = calloc(n, sizeof *p);
    for (uint32_t i = 0; i < n; i++) p[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    CHECK(get(phys, &n, p));
    int ok = 0;
    for (uint32_t i = 0; i < n; i++) {
        printf("# coopmat: M=%u N=%u K=%u  A=%s B=%s C=%s Result=%s%s%s\n",
               p[i].MSize, p[i].NSize, p[i].KSize,
               component_name(p[i].AType), component_name(p[i].BType),
               component_name(p[i].CType), component_name(p[i].ResultType),
               p[i].saturatingAccumulation ? "  saturating" : "",
               p[i].scope == VK_SCOPE_SUBGROUP_KHR ? "" : "  (scope is not subgroup)");
        if (p[i].MSize == TILE && p[i].NSize == TILE && p[i].KSize == TILE
            && p[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR
            && p[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && p[i].scope == VK_SCOPE_SUBGROUP_KHR)
            ok = 1;
    }
    free(p);
    return ok;
}

static void setup(const char *dir)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    CHECK(vkCreateInstance(&ici, NULL, &instance));

    /* matmul_vk.c と同じく、単体 GPU を優先する。MATMUL_VK_DEVICE で番号を指定できる */
    VkPhysicalDevice devs[16];
    uint32_t count = 16;
    VkResult r = vkEnumeratePhysicalDevices(instance, &count, devs);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) CHECK(r);
    if (count == 0) { fflush(stdout), fprintf(stderr, "no Vulkan device\n"); exit(1); }
    const char *want = getenv("MATMUL_VK_DEVICE");
    uint32_t pick = 0;
    int found = 0;
    VkPhysicalDeviceProperties props;
    for (uint32_t i = 0; i < count; i++) {
        vkGetPhysicalDeviceProperties(devs[i], &props);
        printf("# vulkan device %u: %s\n", i, props.deviceName);
        if (!found && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pick = i; found = 1; }
    }
    if (want) pick = (uint32_t)strtoul(want, NULL, 10);
    if (pick >= count) { fflush(stdout), fprintf(stderr, "MATMUL_VK_DEVICE=%u is out of range\n", pick); exit(1); }
    phys = devs[pick];
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("# device: %s (Vulkan %u.%u)\n", props.deviceName,
           VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));
    timestamp_period = props.limits.timestampPeriod;
    if (props.apiVersion < VK_API_VERSION_1_3) {
        fflush(stdout), fprintf(stderr, "Vulkan 1.3 is required\n");
        exit(2);
    }

    if (!has_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        fflush(stdout), fprintf(stderr, "%s is not supported\n", VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        exit(2);
    }
    if (!query_coopmat_properties()) {
        fflush(stdout), fprintf(stderr, "16x16x16 f16*f16+f32 (subgroup scope) is not supported\n");
        exit(2);
    }

    /* 必要な機能が使えるかを調べる */
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &cmf };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!cmf.cooperativeMatrix || !f12.shaderFloat16 || !f11.storageBuffer16BitAccess || !f12.vulkanMemoryModel) {
        fflush(stdout), fprintf(stderr, "missing features: cooperativeMatrix=%u shaderFloat16=%u storageBuffer16BitAccess=%u vulkanMemoryModel=%u\n",
                cmf.cooperativeMatrix, f12.shaderFloat16, f11.storageBuffer16BitAccess, f12.vulkanMemoryModel);
        exit(2);
    }

    /* subgroup の大きさ。指定できるなら、使える大きさをすべて試す（RDNA3 なら 32 と 64） */
    VkPhysicalDeviceVulkan13Properties p13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p13 };
    vkGetPhysicalDeviceProperties2(phys, &p2);
    int size_control = f13.subgroupSizeControl && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    printf("# subgroup size: %u..%u%s\n", p13.minSubgroupSize, p13.maxSubgroupSize,
           size_control ? "" : " (cannot be specified)");
    max_subgroup = p13.maxSubgroupSize;
    if (size_control) {
        for (uint32_t s = p13.minSubgroupSize; s <= p13.maxSubgroupSize && s <= LOCAL_SIZE && nvariants < 4; s *= 2) {
            snprintf(variants[nvariants].name, sizeof variants[0].name, "coopmat_sg%u", s);
            variants[nvariants++].subgroup = s;
        }
    }
    if (nvariants == 0) {
        snprintf(variants[0].name, sizeof variants[0].name, "coopmat");
        variants[0].subgroup = 0;
        nvariants = 1;
    }

    VkQueueFamilyProperties qf[16];
    uint32_t nqf = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    for (queue_family = 0; queue_family < nqf; queue_family++)
        if (qf[queue_family].queueFlags & VK_QUEUE_COMPUTE_BIT) break;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queue_family, .queueCount = 1, .pQueuePriorities = &prio,
    };

    /* 必要な機能だけを有効にする（robustBufferAccess などを有効にすると遅くなりうる） */
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cmf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &en_cmf,
        .subgroupSizeControl = size_control ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups = size_control && f13.computeFullSubgroups ? VK_TRUE : VK_FALSE };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &en13,
        .shaderFloat16 = VK_TRUE, .vulkanMemoryModel = VK_TRUE };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &en12,
        .storageBuffer16BitAccess = VK_TRUE };
    const char *exts[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &en11,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = exts,
    };
    CHECK(vkCreateDevice(phys, &dci, NULL, &device));
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkDescriptorSetLayoutBinding bindings[3];
    for (uint32_t i = 0; i < 3; i++)
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    VkDescriptorSetLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bindings,
    };
    CHECK(vkCreateDescriptorSetLayout(device, &lci, NULL, &set_layout));
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 3 * sizeof(uint32_t) };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    CHECK(vkCreatePipelineLayout(device, &plci, NULL, &pipeline_layout));

    char path[1024];
    snprintf(path, sizeof path, "%s/coopmat.spv", dir);
    size_t len;
    void *code = read_file(path, &len);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code,
    };
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device, &smci, NULL, &module));
    free(code);
    for (int v = 0; v < nvariants; v++) {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .requiredSubgroupSize = variants[v].subgroup,
        };
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       .pNext = variants[v].subgroup ? &rss : NULL,
                       .flags = variants[v].subgroup && en13.computeFullSubgroups
                                ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0,
                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
            .layout = pipeline_layout,
        };
        VkResult pr = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &variants[v].pipeline);
        if (pr != VK_SUCCESS) {     /* この大きさでは作れない実装もありうるので、飛ばして続ける */
            printf("# skip %s (vkCreateComputePipelines returned %d)\n", variants[v].name, pr);
            variants[v].pipeline = VK_NULL_HANDLE;
        }
    }
    vkDestroyShaderModule(device, module, NULL);
    int kept = 0;
    for (int v = 0; v < nvariants; v++)
        if (variants[v].pipeline != VK_NULL_HANDLE) variants[kept++] = variants[v];
    nvariants = kept;
    if (nvariants == 0) { fflush(stdout), fprintf(stderr, "no pipeline could be created\n"); exit(1); }

    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
    };
    CHECK(vkCreateDescriptorPool(device, &dpci, NULL, &desc_pool));
    VkCommandPoolCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = queue_family,
    };
    CHECK(vkCreateCommandPool(device, &cpi, NULL, &cmd_pool));
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2,
    };
    CHECK(vkCreateQueryPool(device, &qpci, NULL, &query_pool));
}

static void barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags src_access,
                    VkPipelineStageFlags dst, VkAccessFlags dst_access)
{
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access, .dstAccessMask = dst_access,
    };
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* C = A · B（A と B は f16）を走らせる。reps 回 dispatch して、1 回あたりの秒数を返す */
static double run(const struct variant *v, uint32_t l, uint32_t m, uint32_t n,
                  float *c, const _Float16 *a, const _Float16 *b, int reps)
{
    VkDeviceSize sa = (VkDeviceSize)l * m * sizeof *a, sb = (VkDeviceSize)m * n * sizeof *b, sc = (VkDeviceSize)l * n * 4;
    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    struct buffer dA = create_buffer(sa, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    struct buffer dB = create_buffer(sb, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    struct buffer dC = create_buffer(sc, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    struct buffer st = create_buffer(sa + sb + sc,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    char *mapped;
    CHECK(vkMapMemory(device, st.mem, 0, VK_WHOLE_SIZE, 0, (void **)&mapped));
    memcpy(mapped, a, sa);
    memcpy(mapped + sa, b, sb);

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = desc_pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout,
    };
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &dsai, &set));
    VkDescriptorBufferInfo dbi[3] = {
        { dA.buf, 0, VK_WHOLE_SIZE }, { dB.buf, 0, VK_WHOLE_SIZE }, { dC.buf, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet w[3];
    for (uint32_t i = 0; i < 3; i++)
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i],
        };
    vkUpdateDescriptorSets(device, 3, w, 0, NULL);

    /* workgroup 1 つに subgroup が 64 / (subgroup の大きさ) 個あり、それぞれがタイルを 1 枚受け持つ。
     * 大きさを指定できないときは最大の大きさを仮定する（多めに起動した分はシェーダが何もせず戻る） */
    uint32_t sg = v->subgroup ? v->subgroup : max_subgroup;
    uint32_t tiles_per_group = sg >= LOCAL_SIZE ? 1 : LOCAL_SIZE / sg;
    uint32_t tiles = (l / TILE) * (n / TILE);
    uint32_t groups = (tiles + tiles_per_group - 1) / tiles_per_group;

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    CHECK(vkAllocateCommandBuffers(device, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    CHECK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdCopyBuffer(cb, st.buf, dA.buf, 1, &(VkBufferCopy){ 0, 0, sa });
    vkCmdCopyBuffer(cb, st.buf, dB.buf, 1, &(VkBufferCopy){ sa, 0, sb });
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdResetQueryPool(cb, query_pool, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, NULL);
    uint32_t dims[3] = { l, m, n };
    vkCmdPushConstants(cb, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof dims, dims);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
    for (int r = 0; r < reps; r++)
        vkCmdDispatch(cb, groups, 1, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(cb, dC.buf, st.buf, 1, &(VkBufferCopy){ 0, sa + sb, sc });
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CHECK(vkCreateFence(device, &fci, NULL, &fence));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CHECK(vkQueueSubmit(queue, 1, &si, fence));
    CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    memcpy(c, mapped + sa + sb, sc);

    uint64_t ts[2];
    CHECK(vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof ts, ts, sizeof ts[0],
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    vkDestroyFence(device, fence, NULL);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cb);
    vkFreeDescriptorSets(device, desc_pool, 1, &set);
    vkUnmapMemory(device, st.mem);
    destroy_buffer(&dA); destroy_buffer(&dB); destroy_buffer(&dC); destroy_buffer(&st);
    return (double)(ts[1] - ts[0]) * timestamp_period * 1e-9 / reps;
}

#define CHECK_TOLERANCE 1e-5

/* f32 から f16 への変換は、コンパイラの _Float16 型に任せる（最近接偶数への丸め） */
static _Float16 *to_f16(size_t len, const float *x)
{
    _Float16 *h = malloc(len * sizeof *h);
    for (size_t i = 0; i < len; i++) h[i] = (_Float16)x[i];
    return h;
}

/* l, m, n は 16 の倍数（coopmat.comp の仮定） */
static const uint32_t check_sizes[][3] = {
    { 16, 16, 16 }, { 32, 48, 16 }, { 48, 16, 80 }, { 64, 128, 32 }, { 128, 64, 192 },
};

int main(int argc, char **argv)
{
    const char *dir = getenv("MATMUL_VK_DIR");
    setup(dir ? dir : ".");

    /* 小さい整数は f16 で正確に表せ、f32 での累算も正確なはずだが、Radeon 780M では
     * 1〜8 ulp ずれる要素が出る（行列演算器の累算が IEEE の f32 の丸めと一致しないらしい）。
     * そこでビット単位の一致は報告するだけにして、合否は相対誤差で決める */
    int ok = 1;
    for (int v = 0; v < nvariants; v++) {
        int vok = 1;
        for (size_t s = 0; s < sizeof check_sizes / sizeof check_sizes[0]; s++) {
            uint32_t l = check_sizes[s][0], m = check_sizes[s][1], n = check_sizes[s][2];
            float *a = malloc((size_t)l * m * 4), *b = malloc((size_t)m * n * 4);
            float *c = malloc((size_t)l * n * 4), *r = malloc((size_t)l * n * 4);
            fill_small_int((size_t)l * m, a, 1);
            fill_small_int((size_t)m * n, b, 2);
            matmul_ref(l, m, n, (float (*)[n])r, (const float (*)[m])a, (const float (*)[n])b);
            _Float16 *ah = to_f16((size_t)l * m, a), *bh = to_f16((size_t)m * n, b);
            run(&variants[v], l, m, n, c, ah, bh, 1);
            if (!exactly_equal((size_t)l * n, c, r)) {
                size_t bad = 0;
                for (size_t i = 0; i < (size_t)l * n; i++) bad += c[i] != r[i];
                double err = max_relative_error((size_t)l * n, c, r);
                printf("# %s %s: l=%u m=%u n=%u  %zu of %zu elements inexact, max relative error %.3g\n",
                       err < CHECK_TOLERANCE ? "inexact" : "FAIL", variants[v].name, l, m, n,
                       bad, (size_t)l * n, err);
                if (err >= CHECK_TOLERANCE) vok = 0;
            }
            free(a); free(b); free(c); free(r); free(ah); free(bh);
        }
        printf("# check %-24s %s\n", variants[v].name, vok ? "OK" : "FAIL");
        ok &= vok;
    }
    if (!ok) return 1;

    if (argc > 1) printf("n\tkernel\tGFLOP/s\n");
    for (int s = 1; s < argc; s++) {
        uint32_t n = (uint32_t)strtoul(argv[s], NULL, 10);
        if (n == 0 || n % TILE != 0) {
            printf("# skip n=%u (not a multiple of %u)\n", n, TILE);
            continue;
        }
        float *a = malloc((size_t)n * n * 4), *b = malloc((size_t)n * n * 4), *c = malloc((size_t)n * n * 4);
        fill_random((size_t)n * n, a, 3);
        fill_random((size_t)n * n, b, 4);
        _Float16 *ah = to_f16((size_t)n * n, a), *bh = to_f16((size_t)n * n, b);
        for (int v = 0; v < nvariants; v++) {
            /* matmul_vk.c と同じく、1 回目の時間から、1 回の投入が 0.5 秒程度に収まる回数を決める（TDR 対策） */
            double t1 = run(&variants[v], n, n, n, c, ah, bh, 1);
            int reps = t1 > 0.05 ? (int)(0.5 / t1) : 10;
            if (reps < 1) reps = 1;
            double sec = run(&variants[v], n, n, n, c, ah, bh, reps);
            printf("%u\t%s\t%.1f\n", n, variants[v].name, gemm_gflops(n, sec));
        }
        free(a); free(b); free(c); free(ah); free(bh);
    }
    return 0;
}
