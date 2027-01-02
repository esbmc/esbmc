double sqrt(double);

int main(void)
{
  double w = sqrt(4.0);
  __ESBMC_assert(w > 1.9 && w < 2.1, "sqrt(4.0) is about 2");
  return 0;
}
