// Safe; PDR needs more frames than --max-k-step allows, k-induction proves it
// at k = 2.
int main()
{
  unsigned int x = 0;
  for (;;)
  {
    if (x < 1000)
      x = x + 1;
    __ESBMC_assert(x <= 1000, "bound");
  }
}
