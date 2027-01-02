#include <assert.h>
#include <dirent.h>
#include <string.h>

int main(void)
{
  DIR *dir = opendir(".");
  if (!dir)
    return 1;
  struct dirent *entry;
  while ((entry = readdir(dir)) != NULL)
  {
    assert(entry->d_name[0] != 0);
  }
  rewinddir(dir);
  assert(dirfd(dir) >= 0);
  int r = closedir(dir);
  assert(r == 0 || r == -1);
  return 0;
}
