double sqrt(double);

int main(void)
{
  double w = sqrt(4.0);
  __ESBMC_assert(w < 1.9, "sqrt(4.0) is below 1.9");
  return 0;
}
