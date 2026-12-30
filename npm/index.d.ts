export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };
export type Metadata = Record<string, JsonValue>;
export type IndexType = "flat" | "hnsw" | "ivf" | "ivf_pq";
export type FilterStrategy = "auto" | "pre" | "post";
export type MetadataFilter = Record<string, JsonValue>;

export interface ClientOptions {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
}

export interface IndexOptions {
  index_type: IndexType;
  hnsw_m?: number;
  hnsw_ef_construction?: number;
  hnsw_ef_search?: number;
  ivf_nlist?: number;
  ivf_nprobe?: number;
  pq_m?: number;
  pq_nbits?: number;
  auto_persist?: boolean;
  filter_selectivity_threshold?: number;
}

export interface CreateCollectionOptions extends Omit<IndexOptions, "index_type"> {
  name: string;
  dimension: number;
  index_type?: IndexType;
}

export interface CollectionStats {
  name: string;
  dimension: number;
  count: number;
  index_type: IndexType;
  auto_persist: boolean;
  hnsw_nodes: number;
  ivf_trained: boolean;
  ivf_lists: number;
  pq_trained: boolean;
  pq_codebook_size: number | null;
  pq_compression_ratio: number | null;
}

export interface VectorInput {
  id: string;
  vector: number[];
  metadata?: Metadata;
}

export interface VectorRecord extends VectorInput {
  metadata: Metadata;
}

export interface SearchOptions {
  vector: number[];
  k?: number;
  ef?: number;
  filter?: MetadataFilter;
  filter_strategy?: FilterStrategy;
}

export interface SearchResult {
  id: string;
  score: number;
  metadata: Metadata;
}

export interface RecallOptions {
  queries: number[][];
  k?: number;
}

export interface RecallResult {
  recall_at_k: number;
  queries: number;
  k: number;
  index_type: IndexType;
}

export class DiBiDBError extends Error {
  constructor(status: number, detail?: unknown);
  readonly status: number;
  readonly detail: unknown;
}

export class DiBiDBClient {
  constructor(options?: ClientOptions);
  health(): Promise<{ status: "ok" }>;
  listCollections(): Promise<{ collections: string[] }>;
  createCollection(options: CreateCollectionOptions): Promise<CollectionStats>;
  getCollection(name: string): Promise<CollectionStats>;
  deleteCollection(name: string): Promise<void>;
  reindex(name: string, options: IndexOptions): Promise<{ name: string; from_index: IndexType; to_index: IndexType; count: number }>;
  upsert(name: string, vector: VectorInput): Promise<{ id: string; count: number }>;
  upsertBatch(name: string, vectors: VectorInput[], options?: { retrain?: boolean }): Promise<{ inserted: number; count: number }>;
  listVectors(name: string, options?: { offset?: number; limit?: number }): Promise<{ count: number; offset: number; limit: number; vectors: SearchResult[] }>;
  getVector(name: string, id: string): Promise<VectorRecord>;
  deleteVector(name: string, id: string): Promise<void>;
  search(name: string, options: SearchOptions): Promise<{ results: SearchResult[] }>;
  evaluateRecall(name: string, options: RecallOptions): Promise<RecallResult>;
  saveCollection(name: string): Promise<{ name: string; path: string }>;
  loadCollection(name: string): Promise<CollectionStats>;
}
