// Both loops jump back to the same statement. The values the inner one is
// entered with have to be saved after that jump, not before the outer loop.
int main(void)
{
  unsigned x = 0, y = 0;
head:
  x++;
  y++;
  if (x < 3)
    goto head;
  y += 3;
  if (x < 6)
    goto head;
  __ESBMC_assert(y > x, "skewed");
  return 0;
}
