#pragma once

#if __cplusplus >= 202002L
namespace std
{
// [vector.erasure] and the like: std::erase_if for a container whose erase
// returns the next iterator.
template <class Container, class Pred>
typename Container::size_type __erase_if(Container &c, Pred pred)
{
  typename Container::size_type n = 0;
  for (auto it = c.begin(); it != c.end();)
  {
    if (pred(*it))
    {
      it = c.erase(it);
      ++n;
    }
    else
      ++it;
  }
  return n;
}
} // namespace std
#endif
