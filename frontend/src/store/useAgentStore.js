import { create } from 'zustand'

export const useAgentStore = create((set) => ({
  status: 'idle', // idle | analyzing | explaining | autotyping
  progressLogs: [],
  pipelineResult: null, // Holds the parsed explanation object
  error: null,
  
  setStatus: (status) => set({ status }),
  
  addProgress: (log) => set((state) => ({ 
    progressLogs: [...state.progressLogs, typeof log === 'string' ? log : JSON.stringify(log)] 
  })),
  
  clearProgress: () => set({ progressLogs: [] }),
  
  setPipelineResult: (res) => set({ pipelineResult: res, status: 'idle' }),
  setError: (error) => set({ error, status: 'idle' }),
  
  reset: () => set({ status: 'idle', progressLogs: [], pipelineResult: null, error: null })
}))
