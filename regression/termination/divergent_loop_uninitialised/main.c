/* Reading t is undefined, not a free choice of the program's, so the
 * divergence check skips the loop and the recurrent-state check finds it. */
int main(void)
{
  while (1)
  {
    int t;
    if (t)
      continue;
    break;
  }
  return 0;
}
