// Both files declare `word` in a linkage specification. Merging them must keep
// next() and main(), which follow it here.
extern "C"
{
  typedef int word;

  int next(word x)
  {
    return x + 1;
  }

  int twice(word x);

  int main()
  {
    __ESBMC_assert(next(1) == 2, "next");
    __ESBMC_assert(twice(1) == 3, "twice");
    return 0;
  }
}
