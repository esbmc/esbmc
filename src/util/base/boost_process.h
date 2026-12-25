#pragma once

// Boost.Process v1 as `bp`, whichever header a Boost release keeps it under:
//
//   - Boost <= 1.86: `boost/process.hpp` IS v1 (v2 not yet shipped),
//                    namespace `boost::process`.
//   - Boost == 1.87: `boost/process/v1.hpp` umbrella exists; the
//                    default `boost/process.hpp` switched to v2.
//                    Use the umbrella, namespace `boost::process::v1`.
//   - Boost >= 1.88: the `boost/process/v1.hpp` umbrella was removed;
//                    v1 is still shipped under `boost/process/v1/*.hpp`
//                    subheaders. Include the ones we use.

#include <boost/version.hpp>

// v1's locale.hpp uses std::codecvt_utf8, deprecated in C++17. Boost is not
// ours to fix and the include lists it with -I rather than -isystem (the
// nlohmann pin needs that precedence, see ExternalDependencies.cmake), so
// -Werror would stop on a third-party header. Silence it across the include
// only.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#if BOOST_VERSION >= 108800
#  include <boost/process/v1/child.hpp>
#  include <boost/process/v1/env.hpp>
#  include <boost/process/v1/group.hpp>
#  include <boost/process/v1/io.hpp>
#  include <boost/process/v1/pipe.hpp>
#  include <boost/process/v1/search_path.hpp>
namespace bp = boost::process::v1;
#elif defined(__APPLE__) || (BOOST_VERSION == 108700)
#  include <boost/process/v1.hpp>
namespace bp = boost::process::v1;
#else
#  include <boost/process.hpp>
namespace bp = boost::process;
#endif
#pragma GCC diagnostic pop
