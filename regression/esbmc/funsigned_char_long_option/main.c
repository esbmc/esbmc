// --funsigned-char makes plain char unsigned, as -funsigned-char does.
int main(void)
{
  char c = -1;
  __ESBMC_assert(c == 255, "plain char is unsigned");
  return 0;
}
