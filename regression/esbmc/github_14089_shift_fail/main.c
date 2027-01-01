int main(void)
{
  unsigned short u = 0xffff;
  // u is promoted to int, which cannot hold 0xffff << 16 (C11 6.5.7p4).
  u <<= 16;
  return 0;
}
