// As github_9788_free_in_loop_fail, but delete[] frees the object (#9788).
static char *buf;
int main()
{
  buf = new char[4];
  for (unsigned i = 0; i < 200; i++)
  {
    if (i == 1)
      delete[] buf;
    if (i == 4)
      buf[0] = 1;
  }
  return 0;
}
