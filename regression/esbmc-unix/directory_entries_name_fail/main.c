#include <dirent.h>
#include <string.h>
int main(void)
{
  char copy[3];
  DIR *dir = opendir(".");
  if (!dir)
    return 1;
  struct dirent *entry = readdir(dir);
  if (entry)
    strcpy(copy, entry->d_name);
  closedir(dir);
  return 0;
}
