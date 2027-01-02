#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
  char *text;
  if (asprintf(&text, "%d", 42) < 0)
    return 0;
  free(text);

  FILE *file = fopen("a", "r+");
  if (!file)
    return 0;
  setlinebuf(file);
  off_t position = ftello(file);
  assert(position >= -1);
  int moved = fseeko(file, 0, SEEK_SET);
  assert(moved == 0 || moved == -1);

  char key[4] = {1, 2, 3, 4};
#ifdef __linux__
  size_t n = fread_unlocked(key, 1, 4, file);
  assert(n <= 4);
  explicit_bzero(key, sizeof(key));
#else
  memset(key, 0, sizeof(key));
#endif
  assert(key[0] == 0 && key[3] == 0);
  return fclose(file);
}
