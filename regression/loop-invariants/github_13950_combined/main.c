/* A goto enters the outer loop past its head, so its invariant is not used.
 * The inner loop, which has none, must not take it. */
_Bool nondet_bool(void);

int main(void)
{
  unsigned i = 0, x = 0;
  if (nondet_bool())
    goto body;
  __ESBMC_loop_invariant(i <= 3 && x == 2 * i);
  while (i < 3)
  {
  body:
    for (int j = 0; j < 2; j++)
      x++;
    i++;
  }
  __ESBMC_assert(x == 6, "end");
}
