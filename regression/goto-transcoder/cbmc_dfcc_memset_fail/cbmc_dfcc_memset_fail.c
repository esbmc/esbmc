void *memset(void *, int, unsigned long);

unsigned char buf[8];

int main(void)
{
  unsigned i = 0;
  while (i < 4)
    __CPROVER_assigns(i, __CPROVER_object_whole(buf))
    __CPROVER_loop_invariant(i <= 4)
  {
    memset(buf + i, 7, 2);
    i++;
  }
  __CPROVER_assert(buf[0] == 0, "buf[0] was overwritten");
  return 0;
}
