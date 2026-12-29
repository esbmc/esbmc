struct dict
{
  long keys[1];
  double values[1];
};
struct dict get(void);

int main()
{
  struct dict d = get();
  __ESBMC_assume(d.keys[0] == 0);
  __ESBMC_assume(d.values[0] == 0x1.bffffffffffc0p-1);
  __ESBMC_assert(d.values[0] != 0.8749999999999929, "value");
  return 0;
}
