// Steps of -4 and 6, neither a multiple of the other.
int main(void)
{
  int down = 600, up = 0;
  while (down > 0)
  {
    down -= 4;
    up += 6;
  }
  __ESBMC_assert(2u * up <= 1812u, "two to three");
  return 0;
}
