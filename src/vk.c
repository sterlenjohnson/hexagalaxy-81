/*
 * Vulkan 1.1 compute bring-up for the Adreno 840 on the Fold 8 Ultra.
 *
 * Everything is resolved at runtime: no Vulkan import library is linked, the
 * loader is dlopen()ed and the vendor ICD is copied into app-private storage
 * so that the Android linker namespace can actually map it.  Vendor-only
 * dependencies are preloaded RTLD_GLOBAL (never the vendor libc++.so) so the
 * ICD's DT_NEEDED entries resolve without putting /vendor/lib64 on any search
 * path.
 */

#define _GNU_SOURCE
#include "vk.h"

#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <vulkan/vulkan.h>

/* ---- state ------------------------------------------------------------- */

struct vk_buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    size_t size;
};

struct vk_prog {
    VkShaderModule mod;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkDescriptorPool pool;
    VkDescriptorSet set;
    uint32_t bindings;
    uint32_t push_bytes;
};

struct vk_ctx {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool cmdpool;
    VkCommandBuffer cmd;
    VkPhysicalDeviceMemoryProperties memprops;
    void *loader;
};

/* Single-context bring-up: entry points are process globals. */
static PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr;
static PFN_vkCreateInstance p_vkCreateInstance;
static PFN_vkDestroyInstance p_vkDestroyInstance;
static PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices;
static PFN_vkGetPhysicalDeviceProperties p_vkGetPhysicalDeviceProperties;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties p_vkGetPhysicalDeviceQueueFamilyProperties;
static PFN_vkGetPhysicalDeviceMemoryProperties p_vkGetPhysicalDeviceMemoryProperties;
static PFN_vkCreateDevice p_vkCreateDevice;
static PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr;
static PFN_vkGetDeviceQueue p_vkGetDeviceQueue;
static PFN_vkDestroyDevice p_vkDestroyDevice;
static PFN_vkCreateCommandPool p_vkCreateCommandPool;
static PFN_vkDestroyCommandPool p_vkDestroyCommandPool;
static PFN_vkResetCommandPool p_vkResetCommandPool;
static PFN_vkAllocateCommandBuffers p_vkAllocateCommandBuffers;
static PFN_vkBeginCommandBuffer p_vkBeginCommandBuffer;
static PFN_vkEndCommandBuffer p_vkEndCommandBuffer;
static PFN_vkCmdBindPipeline p_vkCmdBindPipeline;
static PFN_vkCmdBindDescriptorSets p_vkCmdBindDescriptorSets;
static PFN_vkCmdPushConstants p_vkCmdPushConstants;
static PFN_vkCmdDispatch p_vkCmdDispatch;
static PFN_vkQueueSubmit p_vkQueueSubmit;
static PFN_vkQueueWaitIdle p_vkQueueWaitIdle;
static PFN_vkCreateBuffer p_vkCreateBuffer;
static PFN_vkDestroyBuffer p_vkDestroyBuffer;
static PFN_vkGetBufferMemoryRequirements p_vkGetBufferMemoryRequirements;
static PFN_vkAllocateMemory p_vkAllocateMemory;
static PFN_vkFreeMemory p_vkFreeMemory;
static PFN_vkBindBufferMemory p_vkBindBufferMemory;
static PFN_vkMapMemory p_vkMapMemory;
static PFN_vkUnmapMemory p_vkUnmapMemory;
static PFN_vkCreateDescriptorSetLayout p_vkCreateDescriptorSetLayout;
static PFN_vkDestroyDescriptorSetLayout p_vkDestroyDescriptorSetLayout;
static PFN_vkCreateDescriptorPool p_vkCreateDescriptorPool;
static PFN_vkDestroyDescriptorPool p_vkDestroyDescriptorPool;
static PFN_vkAllocateDescriptorSets p_vkAllocateDescriptorSets;
static PFN_vkUpdateDescriptorSets p_vkUpdateDescriptorSets;
static PFN_vkCreateShaderModule p_vkCreateShaderModule;
static PFN_vkDestroyShaderModule p_vkDestroyShaderModule;
static PFN_vkCreatePipelineLayout p_vkCreatePipelineLayout;
static PFN_vkDestroyPipelineLayout p_vkDestroyPipelineLayout;
static PFN_vkCreateComputePipelines p_vkCreateComputePipelines;
static PFN_vkDestroyPipeline p_vkDestroyPipeline;

#define GIPA(name)                                                            \
    do {                                                                      \
        p_##name = (PFN_##name)p_vkGetInstanceProcAddr(inst, #name);           \
        if (!p_##name) {                                                      \
            fprintf(stderr, "vk: loader has no %s\n", #name);                 \
            goto fail;                                                        \
        }                                                                     \
    } while (0)

#define GDPR(name)                                                            \
    do {                                                                      \
        p_##name = (PFN_##name)p_vkGetDeviceProcAddr(dev, #name);              \
        if (!p_##name) {                                                      \
            fprintf(stderr, "vk: device has no %s\n", #name);                 \
            goto fail;                                                        \
        }                                                                     \
    } while (0)

/* ---- small file helpers ------------------------------------------------ */

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int mkdir_p(const char *path) {
    char tmp[512];
    size_t n = strlen(path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int copy_file(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = fopen(dst, "wb");
    if (!out) {
        fclose(in);
        return -1;
    }
    char buf[1 << 16];
    size_t n;
    int rc = 0;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0)
        if (fwrite(buf, 1, n, out) != n) {
            rc = -1;
            break;
        }
    fclose(in);
    if (fclose(out) != 0) rc = -1;
    if (rc != 0) unlink(dst);
    return rc;
}

/* Read the DT_NEEDED list of an ELF64 shared object. */
static int elf_needed(const char *path, char names[][256], int max, int *count) {
    *count = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    unsigned char *d = malloc((size_t)sz);
    if (!d) {
        fclose(f);
        return -1;
    }
    if (fread(d, 1, (size_t)sz, f) != (size_t)sz) {
        free(d);
        fclose(f);
        return -1;
    }
    fclose(f);

    int rc = -1;
    const size_t fsz = (size_t)sz;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)d;
    if (fsz < sizeof(*eh) || memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 ||
        eh->e_ident[EI_CLASS] != ELFCLASS64)
        goto out;
    if (eh->e_phentsize != sizeof(Elf64_Phdr) || eh->e_phoff > fsz ||
        (size_t)eh->e_phnum > (fsz - (size_t)eh->e_phoff) / sizeof(Elf64_Phdr))
        goto out;
    const Elf64_Phdr *ph = (const Elf64_Phdr *)(d + eh->e_phoff);
    const Elf64_Dyn *dyn = NULL;
    size_t dyn_count = 0;
    for (unsigned i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_DYNAMIC) {
            if (ph[i].p_offset > fsz || ph[i].p_filesz > fsz - (size_t)ph[i].p_offset)
                goto out;
            dyn = (const Elf64_Dyn *)(d + ph[i].p_offset);
            dyn_count = (size_t)ph[i].p_filesz / sizeof(Elf64_Dyn);
        }
    }
    if (!dyn) goto out;
    Elf64_Addr strtab = 0;
    for (size_t i = 0; i < dyn_count; i++)
        if (dyn[i].d_tag == DT_STRTAB) strtab = dyn[i].d_un.d_ptr;
    if (!strtab) goto out;
    const char *str = NULL;
    size_t str_max = 0;
    for (unsigned i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD && strtab >= ph[i].p_vaddr &&
            ph[i].p_filesz >= (strtab - ph[i].p_vaddr) &&
            ph[i].p_offset <= fsz &&
            ph[i].p_filesz <= fsz - (size_t)ph[i].p_offset) {
            size_t off = (size_t)(strtab - ph[i].p_vaddr) + (size_t)ph[i].p_offset;
            if (off < fsz) {
                str = (const char *)(d + off);
                str_max = fsz - off;
            }
            break;
        }
    }
    if (!str) goto out;
    for (size_t i = 0; i < dyn_count && *count < max; i++) {
        if (dyn[i].d_tag != DT_NEEDED) continue;
        if (dyn[i].d_un.d_val >= str_max) continue;
        const char *s = str + dyn[i].d_un.d_val;
        const size_t rem = str_max - (size_t)dyn[i].d_un.d_val;
        const char *nul = (const char *)memchr(s, '\0', rem < 255 ? rem : 255);
        if (!nul) continue;
        size_t slen = (size_t)(nul - s);
        if (slen == 0 || memchr(s, '/', slen) || strstr(s, "..")) continue;
        memcpy(names[*count], s, slen + 1);
        (*count)++;
    }
    rc = 0;
out:
    free(d);
    return rc;
}

/* ---- app-private ICD preparation --------------------------------------- */

static const char *const kVendorDirs[] = {"/vendor/lib64", "/vendor/lib64/hw"};
static const char *const kSystemDirs[] = {"/system/lib64", "/system/lib64/hw"};

static int find_in(const char *const *dirs, size_t n, const char *name,
                   char *out, size_t out_len) {
    for (size_t i = 0; i < n; i++) {
        snprintf(out, out_len, "%s/%s", dirs[i], name);
        if (file_exists(out)) return 0;
    }
    return -1;
}

static void collect_deps_depth(const char *path, const char *dir,
                               char seen[][256], int *nseen, int depth) {
    if (depth > 32 || *nseen >= 256) return;
    char names[64][256];
    int n = 0;
    if (elf_needed(path, names, 64, &n) != 0) return;
    for (int i = 0; i < n; i++) {
        const char *name = names[i];
        /* The platform libc++ is always used; a vendor copy breaks liblog. */
        if (strcmp(name, "libc++.so") == 0) continue;
        int dup = 0;
        for (int j = 0; j < *nseen; j++)
            if (strcmp(seen[j], name) == 0) dup = 1;
        if (dup) continue;
        if (*nseen >= 256) break;
        snprintf(seen[(*nseen)++], 256, "%s", name);

        char dst[512];
        snprintf(dst, sizeof(dst), "%s/%s", dir, name);
        if (file_exists(dst)) {
            collect_deps_depth(dst, dir, seen, nseen, depth + 1);
            continue;
        }
        char sys[512];
        if (find_in(kSystemDirs, 2, name, sys, sizeof(sys)) == 0)
            continue; /* resolved by the platform namespace */

        char src[512];
        if (find_in(kVendorDirs, 2, name, src, sizeof(src)) != 0) {
            fprintf(stderr, "vk: cannot find dependency %s\n", name);
            continue;
        }
        if (copy_file(src, dst) != 0) {
            fprintf(stderr, "vk: cannot copy %s: %s\n", src, strerror(errno));
            continue;
        }
        collect_deps_depth(dst, dir, seen, nseen, depth + 1);
    }
}
static void collect_deps(const char *path, const char *dir,
                         char seen[][256], int *nseen) {
    collect_deps_depth(path, dir, seen, nseen, 0);
}

/* Preload copied vendor libraries so the ICD's DT_NEEDED entries resolve
 * without LD_LIBRARY_PATH.  Retries handle inter-library ordering. */
static void preload_vendor_libs(const char *dir) {
    char names[128][256];
    int n = 0;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL && n < 128) {
        size_t l = strlen(e->d_name);
        if (l < 4 || strcmp(e->d_name + l - 3, ".so") != 0) continue;
        if (strcmp(e->d_name, "vulkan.adreno.so") == 0) continue;
        snprintf(names[n++], 256, "%s", e->d_name);
    }
    closedir(d);

    int pending[128];
    for (int i = 0; i < n; i++) pending[i] = 1;
    int left = n;
    while (left > 0) {
        int progress = 0;
        for (int i = 0; i < n; i++) {
            if (!pending[i]) continue;
            char path[512];
            snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
            if (dlopen(path, RTLD_NOW | RTLD_GLOBAL)) {
                pending[i] = 0;
                left--;
                progress = 1;
            }
        }
        if (!progress) break;
    }
    if (left > 0)
        fprintf(stderr, "vk: warning: %d vendor libraries could not be preloaded\n",
                left);
}

static int prepare_icd(char *json, size_t json_len) {
    const char *dir_env = getenv("FOLD8_VK_DIR");
    const char *home = getenv("HOME");
    char dir[512];
    if (dir_env && *dir_env)
        snprintf(dir, sizeof(dir), "%s", dir_env);
    else if (home)
        snprintf(dir, sizeof(dir), "%s/.cache/fold8-vk", home);
    else {
        fprintf(stderr, "vk: HOME is unset; set FOLD8_VK_DIR\n");
        return -1;
    }
    if (mkdir_p(dir) != 0) {
        fprintf(stderr, "vk: cannot create %s: %s\n", dir, strerror(errno));
        return -1;
    }

    char driver[512];
    snprintf(driver, sizeof(driver), "%s/vulkan.adreno.so", dir);
    if (!file_exists(driver)) {
        const char *src = getenv("FOLD8_VK_DRIVER_SRC");
        if (!src || !*src) src = "/vendor/lib64/hw/vulkan.adreno.so";
        if (copy_file(src, driver) != 0) {
            fprintf(stderr, "vk: cannot copy %s: %s\n", src, strerror(errno));
            return -1;
        }
    }

    char seen[256][256];
    int nseen = 0;
    collect_deps(driver, dir, seen, &nseen);
    preload_vendor_libs(dir);

    snprintf(json, json_len,
             "{\n"
             "    \"ICD\": {\n"
             "        \"api_version\": \"1.1.0\",\n"
             "        \"library_arch\": \"64\",\n"
             "        \"library_path\": \"%s\"\n"
             "    },\n"
             "    \"file_format_version\": \"1.0.1\"\n"
             "}\n",
             driver);
    char json_path[560];
    snprintf(json_path, sizeof(json_path), "%s/adreno_vk.json", dir);
    FILE *f = fopen(json_path, "w");
    if (!f) {
        fprintf(stderr, "vk: cannot write %s: %s\n", json_path, strerror(errno));
        return -1;
    }
    fputs(json, f);
    fclose(f);
    snprintf(json, json_len, "%s", json_path);
    return 0;
}

/* ---- public API -------------------------------------------------------- */

vk_ctx *vk_init(char *dev_name, size_t dev_name_len) {
    if (dev_name && dev_name_len) dev_name[0] = 0;

    const char *loader_path = getenv("FOLD8_VK_LOADER");
    if (!loader_path || !*loader_path) loader_path = "/system/lib64/libvulkan.so";
    void *loader = dlopen(loader_path, RTLD_NOW | RTLD_LOCAL);
    if (!loader) {
        fprintf(stderr, "vk: dlopen(%s) failed: %s\n", loader_path, dlerror());
        return NULL;
    }
    p_vkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
    if (!p_vkGetInstanceProcAddr) {
        fprintf(stderr, "vk: loader has no vkGetInstanceProcAddr: %s\n", dlerror());
        dlclose(loader);
        return NULL;
    }

    /* Point the loader at the app-private Adreno ICD unless the caller
     * already configured one. */
    if (!getenv("VK_ICD_FILENAMES") && !getenv("VK_DRIVER_FILES")) {
        char json[1024];
        if (prepare_icd(json, sizeof(json)) != 0) {
            dlclose(loader);
            return NULL;
        }
        setenv("VK_ICD_FILENAMES", json, 1);
    }

    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    vk_ctx *ctx = NULL;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "fold8-vk",
        .pEngineName = "fold8",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    p_vkCreateInstance = (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!p_vkCreateInstance) {
        fprintf(stderr, "vk: loader has no vkCreateInstance\n");
        goto fail;
    }
    VkResult r = p_vkCreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkCreateInstance failed: %d\n", r);
        goto fail;
    }

    GIPA(vkDestroyInstance);
    GIPA(vkEnumeratePhysicalDevices);
    GIPA(vkGetPhysicalDeviceProperties);
    GIPA(vkGetPhysicalDeviceQueueFamilyProperties);
    GIPA(vkGetPhysicalDeviceMemoryProperties);
    GIPA(vkCreateDevice);
    GIPA(vkGetDeviceProcAddr);

    uint32_t ndev = 0;
    p_vkEnumeratePhysicalDevices(inst, &ndev, NULL);
    if (ndev == 0) {
        fprintf(stderr, "vk: no Vulkan physical devices\n");
        goto fail;
    }
    VkPhysicalDevice *devs = calloc(ndev, sizeof(*devs));
    if (!devs) goto fail;
    p_vkEnumeratePhysicalDevices(inst, &ndev, devs);
    VkPhysicalDevice phys = devs[0];
    free(devs);

    VkPhysicalDeviceProperties props;
    p_vkGetPhysicalDeviceProperties(phys, &props);
    if (dev_name && dev_name_len)
        snprintf(dev_name, dev_name_len, "%s", props.deviceName);

    uint32_t nq = 0;
    p_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties *q = calloc(nq ? nq : 1, sizeof(*q));
    if (!q) goto fail;
    p_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, q);
    int qfam = -1;
    for (uint32_t i = 0; i < nq; i++)
        if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfam = (int)i;
            break;
        }
    free(q);
    if (qfam < 0) {
        fprintf(stderr, "vk: no compute queue family\n");
        goto fail;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = (uint32_t)qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    r = p_vkCreateDevice(phys, &dci, NULL, &dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkCreateDevice failed: %d\n", r);
        goto fail;
    }

    GDPR(vkDestroyDevice);
    GDPR(vkGetDeviceQueue);
    GDPR(vkCreateCommandPool);
    GDPR(vkDestroyCommandPool);
    GDPR(vkResetCommandPool);
    GDPR(vkAllocateCommandBuffers);
    GDPR(vkBeginCommandBuffer);
    GDPR(vkEndCommandBuffer);
    GDPR(vkCmdBindPipeline);
    GDPR(vkCmdBindDescriptorSets);
    GDPR(vkCmdPushConstants);
    GDPR(vkCmdDispatch);
    GDPR(vkQueueSubmit);
    GDPR(vkQueueWaitIdle);
    GDPR(vkCreateBuffer);
    GDPR(vkDestroyBuffer);
    GDPR(vkGetBufferMemoryRequirements);
    GDPR(vkAllocateMemory);
    GDPR(vkFreeMemory);
    GDPR(vkBindBufferMemory);
    GDPR(vkMapMemory);
    GDPR(vkUnmapMemory);
    GDPR(vkCreateDescriptorSetLayout);
    GDPR(vkDestroyDescriptorSetLayout);
    GDPR(vkCreateDescriptorPool);
    GDPR(vkDestroyDescriptorPool);
    GDPR(vkAllocateDescriptorSets);
    GDPR(vkUpdateDescriptorSets);
    GDPR(vkCreateShaderModule);
    GDPR(vkDestroyShaderModule);
    GDPR(vkCreatePipelineLayout);
    GDPR(vkDestroyPipelineLayout);
    GDPR(vkCreateComputePipelines);
    GDPR(vkDestroyPipeline);

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = (uint32_t)qfam,
    };
    r = p_vkCreateCommandPool(dev, &pci, NULL, &cmdpool);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkCreateCommandPool failed: %d\n", r);
        goto fail;
    }

    ctx = calloc(1, sizeof(*ctx));
    if (!ctx) goto fail;
    ctx->inst = inst;
    ctx->phys = phys;
    ctx->dev = dev;
    ctx->qfam = (uint32_t)qfam;
    ctx->cmdpool = cmdpool;
    ctx->loader = loader;
    p_vkGetDeviceQueue(dev, (uint32_t)qfam, 0, &ctx->queue);

    VkCommandBufferAllocateInfo cbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmdpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    r = p_vkAllocateCommandBuffers(dev, &cbi, &ctx->cmd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkAllocateCommandBuffers failed: %d\n", r);
        goto fail;
    }
    p_vkGetPhysicalDeviceMemoryProperties(phys, &ctx->memprops);
    return ctx;

fail:
    if (cmdpool != VK_NULL_HANDLE && p_vkDestroyCommandPool)
        p_vkDestroyCommandPool(dev, cmdpool, NULL);
    if (dev != VK_NULL_HANDLE && p_vkDestroyDevice) p_vkDestroyDevice(dev, NULL);
    if (inst != VK_NULL_HANDLE && p_vkDestroyInstance) p_vkDestroyInstance(inst, NULL);
    dlclose(loader);
    return NULL;
}

void vk_shutdown(vk_ctx *ctx) {
    if (!ctx) return;
    p_vkDestroyCommandPool(ctx->dev, ctx->cmdpool, NULL);
    p_vkDestroyDevice(ctx->dev, NULL);
    p_vkDestroyInstance(ctx->inst, NULL);
    dlclose(ctx->loader);
    free(ctx);
}

vk_buf *vk_buf_new(vk_ctx *ctx, size_t bytes) {
    vk_buf *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->size = bytes;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (p_vkCreateBuffer(ctx->dev, &bci, NULL, &b->buf) != VK_SUCCESS) goto fail;

    VkMemoryRequirements req;
    p_vkGetBufferMemoryRequirements(ctx->dev, b->buf, &req);

    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < ctx->memprops.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = ctx->memprops.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i))) continue;
        if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) !=
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            continue;
        /* Unified LPDDR: prefer the device-local type when it is also
         * host visible. */
        if (type == UINT32_MAX || (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
        if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
    }
    if (type == UINT32_MAX) {
        fprintf(stderr, "vk: no host-visible coherent memory type\n");
        goto fail;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = type,
    };
    if (p_vkAllocateMemory(ctx->dev, &mai, NULL, &b->mem) != VK_SUCCESS) goto fail;
    if (p_vkBindBufferMemory(ctx->dev, b->buf, b->mem, 0) != VK_SUCCESS) goto fail;
    if (p_vkMapMemory(ctx->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map) != VK_SUCCESS)
        goto fail;
    return b;
fail:
    if (b->map) p_vkUnmapMemory(ctx->dev, b->mem);
    if (b->mem) p_vkFreeMemory(ctx->dev, b->mem, NULL);
    if (b->buf) p_vkDestroyBuffer(ctx->dev, b->buf, NULL);
    free(b);
    return NULL;
}

void *vk_buf_map(vk_buf *b) { return b ? b->map : NULL; }

void vk_buf_free(vk_ctx *ctx, vk_buf *b) {
    if (!b) return;
    p_vkUnmapMemory(ctx->dev, b->mem);
    p_vkFreeMemory(ctx->dev, b->mem, NULL);
    p_vkDestroyBuffer(ctx->dev, b->buf, NULL);
    free(b);
}

vk_prog *vk_prog_new(vk_ctx *ctx, const uint32_t *spv, size_t spv_words,
                     uint32_t bindings, uint32_t push_bytes) {
    vk_prog *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->bindings = bindings;
    p->push_bytes = push_bytes;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_words * sizeof(uint32_t),
        .pCode = spv,
    };
    if (p_vkCreateShaderModule(ctx->dev, &smci, NULL, &p->mod) != VK_SUCCESS)
        goto fail;

    VkDescriptorSetLayoutBinding *binds = calloc(bindings, sizeof(*binds));
    if (!binds) goto fail;
    for (uint32_t i = 0; i < bindings; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings,
        .pBindings = binds,
    };
    VkResult r = p_vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &p->dsl);
    free(binds);
    if (r != VK_SUCCESS) goto fail;

    VkPushConstantRange pc = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_bytes,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &p->dsl,
        .pushConstantRangeCount = push_bytes ? 1 : 0,
        .pPushConstantRanges = push_bytes ? &pc : NULL,
    };
    if (p_vkCreatePipelineLayout(ctx->dev, &plci, NULL, &p->layout) != VK_SUCCESS)
        goto fail;

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = p->mod,
            .pName = "main",
        },
        .layout = p->layout,
    };
    if (p_vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                  &p->pipe) != VK_SUCCESS)
        goto fail;

    VkDescriptorPoolSize psz = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = bindings,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &psz,
    };
    if (p_vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &p->pool) != VK_SUCCESS)
        goto fail;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &p->dsl,
    };
    if (p_vkAllocateDescriptorSets(ctx->dev, &dsai, &p->set) != VK_SUCCESS)
        goto fail;
    return p;

fail:
    vk_prog_free(ctx, p);
    return NULL;
}

void vk_prog_free(vk_ctx *ctx, vk_prog *p) {
    if (!p) return;
    if (p->pool) p_vkDestroyDescriptorPool(ctx->dev, p->pool, NULL);
    if (p->pipe) p_vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    if (p->layout) p_vkDestroyPipelineLayout(ctx->dev, p->layout, NULL);
    if (p->dsl) p_vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    if (p->mod) p_vkDestroyShaderModule(ctx->dev, p->mod, NULL);
    free(p);
}

int vk_dispatch(vk_ctx *ctx, vk_prog *p, vk_buf **bufs, uint32_t nbufs,
                const void *push, uint32_t push_bytes,
                uint32_t gx, uint32_t gy, uint32_t gz) {
    if (nbufs != p->bindings || push_bytes != p->push_bytes) return -1;

    VkDescriptorBufferInfo *info = calloc(nbufs, sizeof(*info));
    VkWriteDescriptorSet *wr = calloc(nbufs, sizeof(*wr));
    if (!info || !wr) {
        free(info);
        free(wr);
        return -1;
    }
    for (uint32_t i = 0; i < nbufs; i++) {
        info[i].buffer = bufs[i]->buf;
        info[i].offset = 0;
        info[i].range = VK_WHOLE_SIZE;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = p->set;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &info[i];
    }
    p_vkUpdateDescriptorSets(ctx->dev, nbufs, wr, 0, NULL);
    free(info);
    free(wr);

    if (p_vkResetCommandPool(ctx->dev, ctx->cmdpool, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (p_vkBeginCommandBuffer(ctx->cmd, &bi) != VK_SUCCESS) return -1;
    p_vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    p_vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout,
                             0, 1, &p->set, 0, NULL);
    if (push_bytes)
        p_vkCmdPushConstants(ctx->cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            push_bytes, push);
    p_vkCmdDispatch(ctx->cmd, gx, gy, gz);
    if (p_vkEndCommandBuffer(ctx->cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd,
    };
    if (p_vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    if (p_vkQueueWaitIdle(ctx->queue) != VK_SUCCESS) return -1;
    return 0;
}
