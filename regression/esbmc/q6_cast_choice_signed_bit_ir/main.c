struct flags
{
  int set : 1;
};
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  struct flags f;
  f.set = i >= 1;
  int code = f.set;
  int same = i >= 1 ? -1 : 0;
  if (same == -1)
  {
    if (code == -1)
      __ESBMC_assert(i >= 1, "both hold");
  }
  return 0;
}
