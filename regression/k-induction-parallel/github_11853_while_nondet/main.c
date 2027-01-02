_Bool nondet_bool(void);
int main(void)
{
  int x = 0;
  while (nondet_bool())
    x = 0;
  __ESBMC_assert(x == 0, "");
}
