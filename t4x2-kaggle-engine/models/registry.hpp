#pragma once

#include "arch_descriptor.hpp"

#include <string>
#include <utility>
#include <vector>

namespace t4x2 {

using DescriptorFactory = ArchDescriptor (*)();

const std::vector<std::pair<std::string, DescriptorFactory>> & builtin_model_plugins();

// Returns nullptr when no plug-in is registered for arch.
const ArchDescriptor * find_descriptor(const std::string & arch);

} // namespace t4x2
