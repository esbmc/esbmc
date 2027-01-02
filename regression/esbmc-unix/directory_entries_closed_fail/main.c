#include <dirent.h>
int main(void)
{
  DIR *dir = opendir(".");
  if (!dir)
    return 1;
  struct dirent *entry = readdir(dir);
  closedir(dir);
  return entry ? entry->d_name[0] : 0;
}
