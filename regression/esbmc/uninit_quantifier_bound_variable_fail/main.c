int main(void)
{
  int i;
  _Bool r = __ESBMC_forall(&i, i == i);
  return i;
}
