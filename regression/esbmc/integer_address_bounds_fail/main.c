char x[2] = {1, 1};

int main(void)
{
  unsigned long u = (unsigned long)x;
  u += 16;
  return *(char *)u;
}
