#pragma once

// std::min and std::max for two values. <char_traits.h> includes this, so
// <ios>, <iostream>, <string> and <vector> reach them as libstdc++ and libc++
// do (#7536); the rest of <algorithm> is not pulled in with them.

#if __cplusplus >= 201103L
#  define __ESBMC_MINMAX_CONSTEXPR constexpr
#else
#  define __ESBMC_MINMAX_CONSTEXPR
#endif

namespace std
{
// [alg.min.max]: only operator< is required, and a tie returns the first
// argument.
template <class T>
__ESBMC_MINMAX_CONSTEXPR const T &max(const T &left, const T &right)
{
  return (left < right) ? right : left;
}

template <class T>
__ESBMC_MINMAX_CONSTEXPR const T &min(const T &left, const T &right)
{
  return (right < left) ? right : left;
}
} // namespace std
