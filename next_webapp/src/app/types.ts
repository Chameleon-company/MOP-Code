export enum CATEGORY {
  ALL = "all",
  INTERNET = "internet",
  EV = "ev",
  SECURITY = "security",
}

export enum SEARCH_MODE {
  TITLE = "title",
  // UI mode serialized to the API as "all": title plus description, not notebook body.
  CONTENT = "content",
  // Tag mode is sent through the tag_name query parameter.
  TAG = "tag"
}

export type SearchParams = {
  searchTerm: string;
  searchMode: SEARCH_MODE;
  category: CATEGORY;
};


export interface CaseStudy {
  id: string;
  title: string;
  description: string;
  tags: string[];
  htmlFile: string;
  category?: CATEGORY | string;
  image?: string;
}
