// No integer becomes a pointer here, so the invariant is still used (#14721).
int main(void)
{
  unsigned long i = 0;
  __ESBMC_loop_invariant(i <= 1000);
  while (i < 1000)
    i++;
  __ESBMC_assert(i == 1000, "the counter");
}
