/* 10.7 Vulkan のホスト側。第9.6節の 5 ステップを Vulkan で書くと、これだけの量になる。
 *
 *   ./matmul_vk [n ...]      SPIR-V（*.spv）は実行時に MATMUL_VK_DIR から読む
 *
 * ビルド: cc -std=c17 -O2 matmul_vk.c ../../common/matmul_ref.c ../../common/bench.c -lvulkan -lm
 * シェーダ: glslangValidator -V naive.comp -o naive.spv など */
#include "../../common/bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "../../common/matmul_ref.h"

#define CHECK(e) do { VkResult r_ = (e); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s:%d: Vulkan error %d\n", __FILE__, __LINE__, r_); exit(1); } } while (0)

struct kernel_info {
    const char *name;
    uint32_t block;         /* workgroup 1 つが担当する C のブロックの大きさ */
    VkPipeline pipeline;
};

static struct kernel_info kernels[] = {
    { "naive", 16, VK_NULL_HANDLE }, { "tiled", 16, VK_NULL_HANDLE }, { "regtile", 64, VK_NULL_HANDLE },
    /* TM × TN を変えた版（10.3節の表10-4）。regtile.comp を -DTM=... でコンパイルしたもの */
    { "regtile_1x1", 16, VK_NULL_HANDLE }, { "regtile_2x2", 32, VK_NULL_HANDLE },
    { "regtile_8x8", 128, VK_NULL_HANDLE },
};
#define NKERNELS (sizeof kernels / sizeof kernels[0])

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
static float timestamp_period;      /* タイムスタンプの 1 刻みが何ナノ秒か */
static int have_exec_props;         /* VK_KHR_pipeline_executable_properties を有効にできたか */

struct buffer {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
};

// ANCHOR: memtype
/* 欲しい性質（デバイスローカル、ホストから見える、など）を持つメモリの種類を探す */
static uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
            return i;
    fprintf(stderr, "no suitable memory type\n");
    exit(1);
}
// ANCHOR_END: memtype

static struct buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                   VkMemoryPropertyFlags props)
{
    struct buffer b = { .size = size };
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

/* シェーダのコンパイラの統計（レジスタの数など）を見るための拡張。あれば有効にする */
static void enable_exec_props(VkDeviceCreateInfo *dci)
{
    static const char *ext = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    static VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
    };
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL);
    VkExtensionProperties *props = malloc(n * sizeof *props);
    vkEnumerateDeviceExtensionProperties(phys, NULL, &n, props);
    for (uint32_t i = 0; i < n; i++)
        if (strcmp(props[i].extensionName, ext) == 0) have_exec_props = 1;
    free(props);
    if (!have_exec_props) return;
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &feat };
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!feat.pipelineExecutableInfo) { have_exec_props = 0; return; }
    dci->enabledExtensionCount = 1;
    dci->ppEnabledExtensionNames = &ext;
    dci->pNext = &feat;
}

/* 統計を取るためにパイプラインを作り直し、ドライバが報告する値をすべて印字する */
static void report_stats(const char *dir, const char *name)
{
    if (!have_exec_props) return;
    PFN_vkGetPipelineExecutablePropertiesKHR get_props = (PFN_vkGetPipelineExecutablePropertiesKHR)
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR");
    PFN_vkGetPipelineExecutableStatisticsKHR get_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR");
    if (!get_props || !get_stats) return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.spv", dir, name);
    size_t len;
    void *code = read_file(path, &len);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code,
    };
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device, &smci, NULL, &module));
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
        .layout = pipeline_layout,
    };
    VkPipeline pipeline;
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline));
    VkPipelineInfoKHR pi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline };
    uint32_t nexec = 0;
    CHECK(get_props(device, &pi, &nexec, NULL));
    for (uint32_t e = 0; e < nexec; e++) {
        VkPipelineExecutableInfoKHR ei = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = e,
        };
        uint32_t nstat = 0;
        CHECK(get_stats(device, &ei, &nstat, NULL));
        VkPipelineExecutableStatisticKHR *st = calloc(nstat, sizeof *st);
        for (uint32_t i = 0; i < nstat; i++) st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        CHECK(get_stats(device, &ei, &nstat, st));
        for (uint32_t i = 0; i < nstat; i++) {
            printf("# stats %s: %s = ", name, st[i].name);
            switch (st[i].format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:  printf("%s\n", st[i].value.b32 ? "true" : "false"); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:   printf("%lld\n", (long long)st[i].value.i64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:  printf("%llu\n", (unsigned long long)st[i].value.u64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: printf("%g\n", st[i].value.f64); break;
            default: printf("?\n"); break;
            }
        }
        free(st);
    }
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyShaderModule(device, module, NULL);
    free(code);
}

static void setup(const char *dir)
{
    /* 1. インスタンス、物理デバイス、計算のできるキュー、論理デバイス */
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    CHECK(vkCreateInstance(&ici, NULL, &instance));
    /* 単体 GPU を優先する（Ryzen の内蔵 GPU と Radeon が並ぶ機械など）。
     * MATMUL_VK_DEVICE で番号を指定することもできる */
    VkPhysicalDevice devs[16];
    uint32_t count = 16;
    VkResult r = vkEnumeratePhysicalDevices(instance, &count, devs);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) CHECK(r);
    if (count == 0) { fprintf(stderr, "no Vulkan device\n"); exit(1); }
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
    if (pick >= count) { fprintf(stderr, "MATMUL_VK_DEVICE=%u is out of range\n", pick); exit(1); }
    phys = devs[pick];
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("# device: %s\n", props.deviceName);
    timestamp_period = props.limits.timestampPeriod;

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
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
    };
    enable_exec_props(&dci);
    CHECK(vkCreateDevice(phys, &dci, NULL, &device));
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    // ANCHOR: layout
    /* 3. バインディングのレイアウト：storage buffer が 3 つ（a, b, c）と、push constant で l, m, n */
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

    /* SPIR-V を読んでパイプラインを作る */
    for (size_t k = 0; k < NKERNELS; k++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.spv", dir, kernels[k].name);
        size_t len;
        void *code = read_file(path, &len);
        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code,
        };
        VkShaderModule module;
        CHECK(vkCreateShaderModule(device, &smci, NULL, &module));
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
            .layout = pipeline_layout,
        };
        CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &kernels[k].pipeline));
        vkDestroyShaderModule(device, module, NULL);
        free(code);
    }
    // ANCHOR_END: layout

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

/* C = A · B を走らせる。reps 回 dispatch して、1 回あたりの秒数を返す */
static double run(const struct kernel_info *ki, uint32_t l, uint32_t m, uint32_t n,
                  float *c, const float *a, const float *b, int reps)
{
    VkDeviceSize sa = (VkDeviceSize)l * m * 4, sb = (VkDeviceSize)m * n * 4, sc = (VkDeviceSize)l * n * 4;
    // ANCHOR: buffers
    /* 2. 計算に使うバッファはデバイスローカルに置き、ホストとのやりとりは
     *    ホストから見える別のバッファ（staging）を経由してコピーする */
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
    // ANCHOR_END: buffers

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

    // ANCHOR: record
    /* 4. コマンドバッファに記録する：コピー → dispatch × reps → コピー */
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
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ki->pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, NULL);
    uint32_t dims[3] = { l, m, n };
    vkCmdPushConstants(cb, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof dims, dims);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
    for (int r = 0; r < reps; r++)
        vkCmdDispatch(cb, (n + ki->block - 1) / ki->block, (l + ki->block - 1) / ki->block, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(cb, dC.buf, st.buf, 1, &(VkBufferCopy){ 0, sa + sb, sc });
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    CHECK(vkEndCommandBuffer(cb));

    /* 5. キューに投入し、フェンスで完了を待つ */
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CHECK(vkCreateFence(device, &fci, NULL, &fence));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CHECK(vkQueueSubmit(queue, 1, &si, fence));
    CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    memcpy(c, mapped + sa + sb, sc);
    // ANCHOR_END: record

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

static const uint32_t check_sizes[][3] = {
    { 1, 1, 1 }, { 7, 13, 5 }, { 33, 17, 65 }, { 67, 131, 45 }, { 130, 70, 200 },
};

int main(int argc, char **argv)
{
    const char *dir = getenv("MATMUL_VK_DIR");
    setup(dir ? dir : ".");
    for (size_t k = 0; k < NKERNELS; k++)
        if (strncmp(kernels[k].name, "regtile", 7) == 0) report_stats(dir ? dir : ".", kernels[k].name);

    int ok = 1;
    for (size_t k = 0; k < NKERNELS; k++) {
        int kok = 1;
        for (size_t s = 0; s < sizeof check_sizes / sizeof check_sizes[0]; s++) {
            uint32_t l = check_sizes[s][0], m = check_sizes[s][1], n = check_sizes[s][2];
            float *a = malloc((size_t)l * m * 4), *b = malloc((size_t)m * n * 4);
            float *c = malloc((size_t)l * n * 4), *r = malloc((size_t)l * n * 4);
            fill_small_int((size_t)l * m, a, 1);
            fill_small_int((size_t)m * n, b, 2);
            matmul_ref(l, m, n, (float (*)[n])r, (const float (*)[m])a, (const float (*)[n])b);
            run(&kernels[k], l, m, n, c, a, b, 1);
            if (!exactly_equal((size_t)l * n, c, r)) {
                printf("# FAIL %s: l=%u m=%u n=%u\n", kernels[k].name, l, m, n);
                kok = 0;
            }
            free(a); free(b); free(c); free(r);
        }
        printf("# check %-24s %s\n", kernels[k].name, kok ? "OK" : "FAIL");
        ok &= kok;
    }
    if (!ok) return 1;

    if (argc > 1) printf("n\tkernel\tGFLOP/s\n");
    for (int s = 1; s < argc; s++) {
        uint32_t n = (uint32_t)strtoul(argv[s], NULL, 10);
        float *a = malloc((size_t)n * n * 4), *b = malloc((size_t)n * n * 4), *c = malloc((size_t)n * n * 4);
        fill_random((size_t)n * n, a, 3);
        fill_random((size_t)n * n, b, 4);
        for (size_t k = 0; k < NKERNELS; k++) {
            /* 1 回目は捨てる。ただしその時間から繰り返しの回数を決める。
             * 1 つのコマンドバッファの実行が長すぎると、Windows では GPU が
             * リセットされる（TDR、既定で 2 秒）ので、1 回の投入を 0.5 秒程度に抑える */
            double t1 = run(&kernels[k], n, n, n, c, a, b, 1);
            int reps = t1 > 0.05 ? (int)(0.5 / t1) : 10;
            if (reps < 1) reps = 1;
            double sec = run(&kernels[k], n, n, n, c, a, b, reps);
            printf("%u\t%s\t%.1f\n", n, kernels[k].name, gemm_gflops(n, sec));
        }
        free(a); free(b); free(c);
    }
    return 0;
}
