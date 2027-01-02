unsigned nondet_uint(void);

/* The first loop's early exit jumps to the return block that the second loop
 * holds, as Kani lays out a shared return. */
int main(void)
{
  unsigned n = nondet_uint() % 4, i = 0, r;
  while (i < n)
  {
    if (nondet_uint() == 7)
    {
      r = 1;
      goto out;
    }
    ++i;
  }

  unsigned x = 0;
  __ESBMC_loop_invariant(x % 2 == 0 && x <= 20);
  while (1)
  {
    x += 2;
    __ESBMC_assert(x != 7, "x stays even");
    if (x >= 20)
    {
      r = 0;
    out:
      return r;
    }
  }
}
