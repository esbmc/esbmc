/* The inner loop adds 2 to r, so x keeps its value and the outer loop runs
 * forever. The monotone-counter refinement, which counts steps of one, would
 * take r for 1 and prove that x decreases. */
int main(void)
{
  int x = 5;
  while (x > 0)
  {
    int y = 1;
    int r = 0;
    while (y > 0)
    {
      y = y - 1;
      r = r + 2;
    }
    x = x - 2 + r;
  }
  return 0;
}
