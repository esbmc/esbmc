int main(void)
{
  int down = 10, up = 0;
  while (down > 0)
  {
    down -= 4;
    up += 6;
  }
  __ESBMC_assert(up <= 15, "two to three");
  return 0;
}
