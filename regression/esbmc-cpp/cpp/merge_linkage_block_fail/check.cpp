extern "C"
{
  typedef int word;

  void check(word x)
  {
    __ESBMC_assert(x == 2, "x is 2");
  }
}
