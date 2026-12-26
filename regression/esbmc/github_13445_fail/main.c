unsigned char buf[1000];
void clear(unsigned char *d, unsigned long len)
{
  for (unsigned long i = 0; i < len; i++)
    *d++ = 0;
}
int main(void)
{
  int *p = 0;
  clear(buf, sizeof buf);
  return *p;
}
