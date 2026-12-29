#include "registry.hpp"
#include "nemochonk/nemochonk_plugin.hpp"
#include "qwen35moe/qwen35moe_plugin.hpp"

namespace t4x2 {

const std::vector<std::pair<std::string, DescriptorFactory>> & builtin_model_plugins() {
    static const std::vector<std::pair<std::string, DescriptorFactory>> plugins = {
        { "nemochonk", &make_nemochonk_descriptor },
        { "qwen35moe", &make_qwen35moe_descriptor },
    };
    return plugins;
}

const ArchDescriptor * find_descriptor(const std::string & arch) {
    static const std::vector<ArchDescriptor> cache = [] {
        std::vector<ArchDescriptor> out;
        for (const auto & p : builtin_model_plugins()) {
            ArchDescriptor d = p.second();
            d.validate_or_throw();
            out.push_back(std::move(d));
        }
        return out;
    }();
    for (const auto & d : cache) {
        if (d.arch == arch) {
            return &d;
        }
    }
    return nullptr;
}

} // namespace t4x2
