/* esbmc/esbmc#13298: a claim symex discharges at every step is passed once the
   forward condition closes the run. */
int main(void)
{
  int x = 0;
  while (x < 3)
  {
    x++;
    __ESBMC_assert(x < 9, "x below 9");
    __ESBMC_assert(x != 4, "x is not 4");
  }
  return 0;
}
