// The loop with two back edges starts at j = 0 on each of three entries. That is
// no cycle, as the state saved on one entry must not be compared on the next.
int main(void)
{
  int a[3] = {1, 1, 0};
  for (int x = 0; x < 3; x++)
  {
    int j = 0;
    goto test;
  body:
    j++;
  test:
    if (j == 0)
      goto body;
    else if (a[j] != 0)
      goto body;
  }
  return 0;
}
