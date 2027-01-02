void __ESBMC_unsupported(const char *construct);
int nondet_int(void);
int main(void)
{
  const char *name = nondet_int() ? "x" : "y";
  __ESBMC_unsupported(name);
}
