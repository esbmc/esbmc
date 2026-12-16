// --funsigned-char makes plain char unsigned, so -1 stored in it is not < 0.
int main(void)
{
  char c = -1;
  __ESBMC_assert(c < 0, "plain char is signed");
  return 0;
}
