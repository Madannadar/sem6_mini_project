'use client'

import React, { useState } from 'react';

interface Defect {
  id: number;
  type: string;
  original_type: string;
  size: string;
  confidence: number;
  coordinates: number[];
  cost: number;
  repair_time: number;
}

interface EstimatesData {
  defects: Defect[];
  total_cost: number;
  total_time: number;
}

export default function DetectPage() {
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [outputUrl, setOutputUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [estimates, setEstimates] = useState<EstimatesData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      
      // Check if the file is an image
      if (!file.type.startsWith('image/')) {
        setError('Please upload an image file');
        return;
      }
      
      setImageFile(file);
      setOutputUrl(null); // Reset output
      setEstimates(null); // Reset estimates
      
      // Create preview URL
      const reader = new FileReader();
      reader.onload = () => {
        setPreviewUrl(reader.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleSubmit = async () => {
    if (!imageFile) return;

    const formData = new FormData();
    formData.append('image', imageFile);

    setIsLoading(true);
    setError(null);

    try {
      // Get estimates data
      console.log("Fetching estimates data...");
      const estimatesRes = await fetch('http://localhost:5000/detect', {
        method: 'POST',
        body: formData,
      });
      
      console.log("abc", estimatesRes);
      
      if (!estimatesRes.ok) {
        throw new Error(`Server returned ${estimatesRes.status}: ${await estimatesRes.text()}`);
      }
      
      const estimatesData = await estimatesRes.json();
      console.log("estimatesData", estimatesData);
      setEstimates(estimatesData.estimates);
      
      // Get the processed image separately
      const imageFormData = new FormData();
      imageFormData.append('image', imageFile);
      
      console.log("Fetching processed image...");
      const imageRes = await fetch('http://localhost:5000/detect_image', {
        method: 'POST',
        body: imageFormData,
      });
      
      if (!imageRes.ok) {
        throw new Error(`Server returned ${imageRes.status}: ${await imageRes.text()}`);
      }
      
      const blob = await imageRes.blob();
      const url = URL.createObjectURL(blob);
      setOutputUrl(url);
    } catch (error) {
      console.error('Error processing image:', error);
      setError(error instanceof Error ? error.message : 'An unknown error occurred');
    } finally {
      setIsLoading(false);
    }
  };

  // Helper function to get defect type color and costs
  const getDefectTypeInfo = (type: string) => {
    switch (type) {
      case 'rust':
        return {
          bg: 'bg-amber-100',
          text: 'text-amber-800',
          dot: 'bg-amber-500',
          border: 'border-amber-200',
          costLabel: 'Low Cost',
          cost: '$250',
          time: '2 hours'
        };
      case 'dent':
        return {
          bg: 'bg-blue-100',
          text: 'text-blue-800',
          dot: 'bg-blue-500',
          border: 'border-blue-200',
          costLabel: 'Medium Cost',
          cost: '$800',
          time: '5 hours'
        };
      case 'hole':
        return {
          bg: 'bg-red-100',
          text: 'text-red-800',
          dot: 'bg-red-500',
          border: 'border-red-200',
          costLabel: 'High Cost',
          cost: '$2,000',
          time: '10 hours'
        };
      default:
        return {
          bg: 'bg-gray-100',
          text: 'text-gray-800',
          dot: 'bg-gray-500',
          border: 'border-gray-200',
          costLabel: 'Unknown',
          cost: 'Varies',
          time: 'Varies'
        };
    }
  };

  // Helper function to display size information
  // const getSizeLabel = (size: string) => {
  //   switch (size) {
  //     case 'small':
  //       return 'Small';
  //     case 'medium':
  //       return 'Medium';
  //     case 'large':
  //       return 'Large';
  //     default:
  //       return 'Unknown';
  //   }
  // };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-slate-100 py-8 px-4">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-8">
          <h1 className="text-3xl md:text-4xl font-bold text-slate-800 mb-2">Container Defect Analysis</h1>
          <p className="text-slate-600 max-w-2xl mx-auto">Upload shipping container images to detect defects, estimate repair costs, and predict repair time.</p>
        </div>
        
        <div className="bg-white rounded-xl shadow-lg p-6 mb-8">
          <h2 className="text-xl font-semibold text-slate-700 mb-4">Upload Container Image</h2>
          
          <div className="flex flex-col sm:flex-row gap-4 items-center">
            <div className="relative w-full">
              <input 
                type="file" 
                accept="image/*" 
                onChange={handleFileChange}
                className="hidden" 
                id="file-upload"
              />
              <label 
                htmlFor="file-upload" 
                className="flex items-center justify-center w-full border-2 border-dashed border-slate-300 hover:border-blue-400 rounded-lg p-6 cursor-pointer transition-colors"
              >
                <div className="text-center">
                  <div className="flex justify-center mb-2">
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                    </svg>
                  </div>
                  {previewUrl ? (
                    <p className="text-sm text-slate-600">Image selected - Click to change</p>
                  ) : (
                    <p className="text-sm text-slate-600">Click to select a container image</p>
                  )}
                </div>
              </label>
            </div>
            <button
              onClick={handleSubmit}
              disabled={!imageFile || isLoading}
              className="bg-blue-500 hover:bg-blue-600 text-white font-medium px-8 py-3 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-200 whitespace-nowrap flex items-center justify-center min-w-[140px]"
            >
              {isLoading ? (
                <>
                  <svg className="animate-spin -ml-1 mr-2 h-4 w-4 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  Processing
                </>
              ) : 'Analyze Image'}
            </button>
          </div>
          
          {previewUrl && (
            <div className="mt-4 flex justify-center">
              <div className="relative overflow-hidden rounded-lg shadow-md max-h-64">
                <img src={previewUrl} alt="Preview" className="object-contain w-full h-full" />
              </div>
            </div>
          )}
          
          {error && (
            <div className="bg-red-50 border-l-4 border-red-500 text-red-700 p-4 mt-4 rounded">
              <p>{error}</p>
            </div>
          )}
        </div>

        {isLoading && (
          <div className="w-full text-center py-8 flex flex-col items-center space-y-4">
            <div className="w-12 h-12 border-4 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
            <p className="text-lg text-slate-700">Analyzing container defects, please wait...</p>
          </div>
        )}

        {outputUrl && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-8">
            <div className="bg-white rounded-xl shadow-lg overflow-hidden">
              <div className="p-4 bg-slate-800 text-white">
                <h2 className="text-xl font-semibold">Detection Results</h2>
              </div>
              <div className="p-4">
                <img 
                  src={outputUrl} 
                  alt="Detection Result" 
                  className="w-full rounded shadow-sm" 
                />
              </div>
            </div>
            
            {estimates && (
              <div className="bg-white rounded-xl shadow-lg overflow-hidden">
                <div className="p-4 bg-slate-800 text-white">
                  <h2 className="text-xl font-semibold">Repair Estimates</h2>
                </div>
                <div className="p-6">
                  <div className="mb-4 px-4 py-3 bg-blue-50 text-blue-800 rounded-lg">
                    <p className="text-sm">Costs and repair times are determined by defect type only, regardless of size for now....</p>
                  </div>
                  
                  <div className="mb-6 bg-slate-50 rounded-lg p-4">
                    <div className="grid grid-cols-2 gap-4">
                      <div className="p-4 border border-slate-200 rounded-lg bg-white">
                        <div className="text-slate-500 text-sm font-medium mb-1">Total Cost:</div>
                        <div className="text-green-600 text-2xl font-bold">${estimates.total_cost.toLocaleString()}</div>
                      </div>
                      <div className="p-4 border border-slate-200 rounded-lg bg-white">
                        <div className="text-slate-500 text-sm font-medium mb-1">Total Time:</div>
                        <div className="text-blue-600 text-2xl font-bold">{estimates.total_time} hours</div>
                      </div>
                    </div>
                  </div>
                  
                  <h3 className="font-medium text-lg mb-3 text-slate-700">Defect Details:</h3>
                  {estimates.defects.length > 0 ? (
                    <div className="space-y-3 max-h-[400px] overflow-y-auto pr-2">
                      {estimates.defects.map((defect) => {
                        const typeInfo = getDefectTypeInfo(defect.type);
                        return (
                          <div key={defect.id} className={`border ${typeInfo.border} rounded-lg bg-white hover:shadow-md transition-shadow`}>
                            <div className={`p-3 ${typeInfo.bg} rounded-t-lg flex justify-between items-center`}>
                              <div className="flex items-center">
                                <span className={`inline-block w-3 h-3 rounded-full mr-2 ${typeInfo.dot}`}></span>
                                <span className={`font-medium capitalize ${typeInfo.text}`}>{defect.type}</span>
                              </div>
                              {/* <span className="text-slate-500 font-medium">
                                Size: {getSizeLabel(defect.size)}
                              </span> */}
                            </div>
                            <div className="p-3">
                              <div className="grid grid-cols-3 gap-3 text-center">
                                <div>
                                  <div className="text-slate-500 mb-1">Confidence</div>
                                  <div className="font-medium text-slate-600">{defect.confidence}%</div>
                                </div>
                                <div>
                                  <div className="text-slate-500 mb-1">Cost</div>
                                  <div className="font-medium text-green-600">${defect.cost}</div>
                                </div>
                                <div>
                                  <div className="text-slate-500 mb-1">Time</div>
                                  <div className="font-medium text-blue-600">{defect.repair_time} hrs</div>
                                </div>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="text-center p-8 bg-slate-50 rounded-lg">
                      <svg xmlns="http://www.w3.org/2000/svg" className="h-10 w-10 text-slate-400 mx-auto mb-2" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                      </svg>
                      <p className="text-slate-600">No defects detected in this container</p>
                    </div>
                  )}
                  
                  {/* Fixed Cost Legend */}
                  {estimates.defects.length > 0 && (
                    <div className="mt-6 p-3 bg-slate-50 rounded-lg">
                      <h4 className="text-sm font-medium text-slate-700 mb-2">Fixed Repair Costs:</h4>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                        <div className="flex items-center">
                          <span className="inline-block w-3 h-3 rounded-full mr-2 bg-amber-500"></span>
                          <span className="text-slate-600">Rust: $250 / 2hrs</span>
                        </div>
                        <div className="flex items-center">
                          <span className="inline-block w-3 h-3 rounded-full mr-2 bg-blue-500"></span>
                          <span className="text-slate-600">Dent: $800 / 5hrs</span>
                        </div>
                        <div className="flex items-center">
                          <span className="inline-block w-2 h-3 rounded-full mr-2 bg-red-500"></span>
                          <span className="text-slate-600">Hole: $2000 / 10hrs</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
        
        <footer className="text-center text-slate-500 text-sm mt-8">
          Container Defect Analysis System &copy; {new Date().getFullYear()}
        </footer>
      </div>
    </div>
  );
}