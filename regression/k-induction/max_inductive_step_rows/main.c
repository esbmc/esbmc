/* "x is 0" is inductive and needs the step's hypothesis; "y is below 1000" is
   not provable within the bounds. --max-inductive-step below the last k must
   not cost the first claim its proof. */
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
    y++;
  }
  return 0;
}
