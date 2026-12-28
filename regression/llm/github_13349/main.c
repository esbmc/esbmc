/* GitHub #13349, with a valid pointer. */
int main(void)
{
  int i = 0;
  int x = 0;
  int *p = &x;
  *p = 1;
  while (i < 100000)
    i++;
  __ESBMC_assert(i == 100000 && x == 1, "exit state");
  return 0;
}
