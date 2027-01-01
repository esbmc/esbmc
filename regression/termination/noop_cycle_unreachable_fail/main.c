// The inner loop repeats forever once x > 3.
int main(void)
{
  unsigned x = 7;
  for (unsigned j = 0; j != 5; j++)
    while (x != 0)
    {
      if (x > 3)
        continue;
      x--;
    }
  return 0;
}
