// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace t4sparse {

/// The current device's SM version x10 (e.g. 120), or 0 without a device.
int device_sm() noexcept;

}  // namespace t4sparse
