// The inner loop would repeat forever at x > 3, but x is at most 2.
int main(void)
{
  unsigned x = 2;
  for (unsigned j = 0; j != 5; j++)
    while (x != 0)
    {
      if (x > 3)
        continue;
      x--;
    }
  return 0;
}
