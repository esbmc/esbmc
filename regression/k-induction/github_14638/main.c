_Bool nondet_bool(void);

/* "y is 0" is proved at k = 2. "a is not 5" is proved at k = 4, and only while
   "y is 0" is still there to be assumed. */
int main(void)
{
  unsigned a = 1, b = 2, c = 3, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(y == 0, "y is 0");
    __ESBMC_assert(a != 5, "a is not 5");
    unsigned t = a;
    a = y == 100 ? 5 : b;
    b = c;
    c = t;
    y = y ? y + 1 : 0;
  }
  return 0;
}
