#include <vulkan/vulkan.h>
#include "device.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int extensionSupported(VkPhysicalDevice physicalDevice, const char* name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &count, NULL) != VK_SUCCESS) return 0;
    VkExtensionProperties* props = (VkExtensionProperties*)malloc(sizeof(VkExtensionProperties) * count);
    if (props == NULL) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &count, props) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; i++) {
            if (strcmp(props[i].extensionName, name) == 0) {
                found = 1;
                break;
            }
        }
    }
    free(props);
    return found;
}

static uint32_t querySubgroupSize(VkPhysicalDevice physicalDevice) {
    VkPhysicalDeviceSubgroupProperties subgroup = {0};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2 = {0};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
    return subgroup.subgroupSize ? subgroup.subgroupSize : 32;
}

device createDevice() {
    device dev = {0};

    VkApplicationInfo appInfo = {0};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Compute";
    appInfo.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo createInfo = {0};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    if (vkCreateInstance(&createInfo, NULL, &dev.instance) != VK_SUCCESS) {
        fprintf(stderr, "Error: Failed to create Vulkan instance!\n");
        exit(EXIT_FAILURE);
    }

    uint32_t deviceCount = 1;
    vkEnumeratePhysicalDevices(dev.instance, &deviceCount, &dev.physicalDevice);
    if (deviceCount == 0) {
        fprintf(stderr, "Error: No Vulkan-compatible GPU found!\n");
        exit(EXIT_FAILURE);
    }

    dev.subgroupSize = querySubgroupSize(dev.physicalDevice);

    VkPhysicalDeviceVulkan11Features v11 = {0};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features v12 = {0};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.pNext = &v11;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeatures = {0};
    coopFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coopFeatures.pNext = &v12;
    VkPhysicalDeviceFeatures2 feats2 = {0};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &coopFeatures;
    vkGetPhysicalDeviceFeatures2(dev.physicalDevice, &feats2);

    int coopExt = extensionSupported(dev.physicalDevice, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    int coopAvailable = 0;
    if (coopExt && coopFeatures.cooperativeMatrix) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getCoop =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
                dev.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (getCoop != NULL) {
            uint32_t count = 0;
            if (getCoop(dev.physicalDevice, &count, NULL) == VK_SUCCESS && count > 0) {
                VkCooperativeMatrixPropertiesKHR* props =
                    (VkCooperativeMatrixPropertiesKHR*)calloc(count, sizeof(VkCooperativeMatrixPropertiesKHR));
                if (props != NULL) {
                    for (uint32_t i = 0; i < count; i++) {
                        props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    }
                    if (getCoop(dev.physicalDevice, &count, props) == VK_SUCCESS) {
                        for (uint32_t i = 0; i < count; i++) {
                            VkCooperativeMatrixPropertiesKHR* p = &props[i];
                            if (p->MSize == 16 && p->NSize == 16 && p->KSize == 16 &&
                                p->AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                p->BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                p->CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                p->ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                p->scope == VK_SCOPE_SUBGROUP_KHR) {
                                coopAvailable = 1;
                                break;
                            }
                        }
                    }
                    free(props);
                }
            }
        }
    }

    if (coopAvailable && dev.subgroupSize != 64) coopAvailable = 0;
    if (coopAvailable && getenv("PUMICE_NO_COOPMAT") != NULL) coopAvailable = 0;
    dev.coopMatrix = coopAvailable;
    fprintf(stderr, "device: subgroup=%u cooperative_matrix_int8=%s\n",
            dev.subgroupSize, coopAvailable ? "on" : "off");

    VkPhysicalDeviceVulkan11Features enable11 = {0};
    enable11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features enable12 = {0};
    enable12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enable12.pNext = &enable11;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enableCoop = {0};
    enableCoop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (coopAvailable) {
        enableCoop.cooperativeMatrix = VK_TRUE;
        enableCoop.pNext = &enable12;
    }

    if (v11.shaderDrawParameters) enable11.shaderDrawParameters = VK_TRUE;
    if (v11.storageBuffer16BitAccess) enable11.storageBuffer16BitAccess = VK_TRUE;
    if (v11.uniformAndStorageBuffer16BitAccess) enable11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    if (v12.shaderFloat16) enable12.shaderFloat16 = VK_TRUE;
    if (v12.shaderInt8) enable12.shaderInt8 = VK_TRUE;
    if (v12.storageBuffer8BitAccess) enable12.storageBuffer8BitAccess = VK_TRUE;
    if (v12.uniformAndStorageBuffer8BitAccess) enable12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    if (v12.shaderSubgroupExtendedTypes) enable12.shaderSubgroupExtendedTypes = VK_TRUE;

    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueCreateInfo = {0};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = 0;
    queueCreateInfo.queueCount = 1;
    queueCreateInfo.pQueuePriorities = &queuePriority;

    const char* extensions[1] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkDeviceCreateInfo deviceCreateInfo = {0};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.pNext = coopAvailable ? (void*)&enableCoop : (void*)&enable12;
    deviceCreateInfo.queueCreateInfoCount = 1;
    deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;
    if (coopAvailable) {
        deviceCreateInfo.enabledExtensionCount = 1;
        deviceCreateInfo.ppEnabledExtensionNames = extensions;
    }

    if (vkCreateDevice(dev.physicalDevice, &deviceCreateInfo, NULL, &dev.device) != VK_SUCCESS) {
        fprintf(stderr, "Error: Failed to create logical device!\n");
        exit(EXIT_FAILURE);
    }
    vkGetDeviceQueue(dev.device, 0, 0, &dev.queue);
    return dev;
}

void destroyDevice(device dev) {
    vkDestroyDevice(dev.device, NULL);
    vkDestroyInstance(dev.instance, NULL);
}

void dumpMemoryInfo(VkPhysicalDevice physicalDevice) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &mp);

    fprintf(stderr, "== memory heaps ==\n");
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        fprintf(stderr, "  heap[%u]: %.0f MB  %s\n", i,
                (double)mp.memoryHeaps[i].size / (1024.0 * 1024.0),
                (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "DEVICE_LOCAL" : "system");
    }

    fprintf(stderr, "== memory types ==\n");
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        fprintf(stderr, "  type[%u] -> heap[%u] : %s%s%s%s\n", i, mp.memoryTypes[i].heapIndex,
                (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "DEVICE_LOCAL " : "",
                (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? "HOST_VISIBLE " : "",
                (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "HOST_COHERENT " : "",
                (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "HOST_CACHED " : "");
    }
}
