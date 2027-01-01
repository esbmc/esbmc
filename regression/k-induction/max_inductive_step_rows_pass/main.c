/* As max_inductive_step_rows, with a second claim the capped inductive step
   proves too. */
int nondet_int(void);

int main(void)
{
  int x = 0;
  unsigned y = 0;
  while (nondet_int())
  {
    __ESBMC_assert(x == 0, "x is 0");
    __ESBMC_assert(y < 1000, "y is below 1000");
    x = 2 * x;
    y = (y + 1) % 1000;
  }
  return 0;
}
